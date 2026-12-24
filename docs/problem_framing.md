# Problem Framing Final (v2.0)
## Primary Care Cardiovascular Risk Stratification & Preventive Follow-Up CDSS

| Metadata | Detail |
|---|---|
| **Status** | **FINAL BASELINE — Terimplementasi Penuh pada CDSS v2.0** |
| **Versi Dokumen** | v2.0 (menggantikan framing lama berbasis UCI Cleveland 1988) |
| **Tanggal** | 23 Desember 2026 (implementasi v2.0 diverifikasi 24 Desember 2026) |
| **Gerbang Klinis** | **Framing A** — Skrining & Stratifikasi Risiko Kardiovaskular Primer di Layanan Primer (FKTP / CKG / MCU) |
| **Track Pengembangan** | **Track 2-Ready** (*Indonesia Clinical & SATUSEHAT FHIR R4-Ready*) di atas fondasi data & validasi ilmiah terbuka (**Track 1**) |
| **Prinsip Utama** | ***Decision-First & Zero Legacy Dataset Anchoring*** |

> [!IMPORTANT]
> **Deklarasi Penghentian Dataset Lama (`heart.csv`):**  
> Dataset `heart.csv` (redistribusi Kaggle 1.025 baris dari UCI Cleveland 1988) secara resmi dinyatakan **DEPRECATED** dan **tidak dijadikan acuan** pemilihan fitur, definisi target, populasi pasien, ambang keputusan, maupun arsitektur evaluasi. Seluruh *Solution Design* dan *Data Ingestion* pada Tahap 2 wajib diturunkan dari dokumen ini dan lulus *Data Acceptance Criteria* (Bagian 5).

---

## 1. Latar Belakang & Masalah Nyata di Industri (2026)

Penyakit kardiovaskular bukan hanya beban mortalitas terbesar, tetapi juga **tekanan pembiayaan kesehatan nomor satu di Indonesia**. Masalah terbesar saat ini tidak berada di ruang kateterisasi tersier, melainkan di **kegagalan deteksi dini dan tindak lanjut faktor risiko kardiometabolik di layanan primer (hulu)**.

- **Beban Pembiayaan Katastropik (BPJS Kesehatan):** Total biaya 7 penyakit katastropik mencapai **Rp 50,3 triliun** untuk **59,9 juta kasus** pada tahun 2025 (**26,42%** dari seluruh biaya pelayanan kesehatan BPJS). Penyakit jantung menempati peringkat #1 (sepanjang 2024 sendiri menyerap **Rp 14,6 triliun** untuk **25,8 juta kasus**).
- **Prevalensi Faktor Risiko Hulu (SKI 2023):** Prevalensi hipertensi nasional mencapai **30,8%**, diikuti beban diabetes melitus, dislipidemia, obesitas, dan merokok yang kerap tidak terkelola sebelum memicu komplikasi berat.
- **Gelombang Data Skrining Tanpa Tindak Lanjut Terstandar (CKG 2026):** Program **Cek Kesehatan Gratis (CKG) Kemenkes RI** telah beroperasi di **>10.000 Puskesmas** dan melayani **109,3 juta jiwa** sepanjang 2026 (per Oktober 2026). *Bottleneck* operasional terbesar di FKTP adalah menerjemahkan angka pemeriksaan rutin menjadi **stratifikasi risiko absolut dan keputusan intervensi/rujukan** secara cepat dan konsisten dalam waktu konsultasi singkat.
- **Pergeseran Paradigma Kardiologi Global (2024–2026):** Studi **ORFAN** (*The Lancet*, Juni 2024, `N = 40.091`) membuktikan **81,1%** pasien CCTA tanpa stenosis obstruktif (>50%) tetap menyumbang **66,3% MACE** dan **63,7% kematian jantung** akibat plak non-obstruktif dan inflamasi. Oleh karena itu, pendekatan modern beralih dari sekadar mencari stenosis berat ke **pencegahan hulu kardiometabolik (Cardiovascular-Kidney-Metabolic / CKM)** sebagaimana diadopsi oleh **AHA PREVENT (2024)**, **2025 AHA/ACC High Blood Pressure Guideline**, **2026 ACC/AHA Dyslipidemia Guideline**, dan **ESC SCORE2 / SCORE2 Asia-Pacific**.

### Perbandingan Framing Lama vs. Framing Final v2.0

| Dimensi | Framing Lama (Ditinggalkan) | Framing Final v2.0 (Dikunci) |
|---|---|---|
| **Titik Awal** | *Dataset-first* (UCI Cleveland 1988 / Kaggle) | *Decision-first* (keputusan klinis nyata pada satu titik alur kerja) |
| **Tahap Klinis** | Campuran skrining primer + *stress ECG* + fluoroskopi/nuklir invasif | **1 gerbang klinis tunggal** pada titik waktu T₀ di layanan primer |
| **Pengguna Target** | Ganda & ambigu (*"klinisi serta pasien"*) | **Tunggal: Tenaga medis / dokter umum FKTP & MCU (*HCP-facing*)** |
| **Pertanyaan Inti** | *"Apakah pasien sakit jantung (0/1)?"* | *"Berapa risiko kardiovaskular absolut 10 tahun pasien ini, dan aksi preventif/rujukan apa yang tepat hari ini?"* |
| **Bentuk Output** | Probabilitas tak terkalibrasi + cutoff biner `0.5` | **Risiko absolut terkalibrasi** → 4 jenjang tindakan berbasis pedoman |
| **Target Klinis** | Stenosis angiografi >50% pada kohort rujukan 1981–1984 | Kejadian kardiovaskular hulu (CVD/ASCVD/CKM) pada dewasa asimtomatik |
| **Posisi Regulasi** | Melanggar batas *Non-Device CDS* (hadapi pasien + skor *black-box*) | Koridor jelas: **HCP-facing CDS berbasis pedoman transparan + lapisan ML riset terkalibrasi** |

---

## 2. Pernyataan Masalah Inti & Persona Pengguna

### Core Problem Statement
> **Bagaimana membantu dokter umum dan tenaga medis di fasilitas layanan kesehatan tingkat pertama (FKTP: Puskesmas, Klinik Pratama) dan layanan Medical Check-Up (MCU)** melakukan **stratifikasi risiko kardiovaskular absolut yang akurat, terkalibrasi, dan dapat ditinjau secara independen** pada **orang dewasa asimtomatik usia 30–79 tahun tanpa riwayat penyakit kardiovaskular**, tepat pada saat kunjungan skrining rutin (T₀), **hanya menggunakan data klinis dan laboratorium dasar yang benar-benar tersedia di layanan primer**, sehingga dokter dapat menetapkan **intervensi preventif, pemantauan, atau rujukan terarah** sesuai pedoman modern (**AHA PREVENT**, **ESC SCORE2 Asia-Pacific**, **JAKVAS**, **PERKI / PNPK Kemenkes**) dalam waktu **< 60 detik**?

### Persona Pengguna
- **Pengguna Primer (Tunggal):** Dokter umum, perawat terlatih (*care team* di bawah supervisi dokter), atau dokter MCU di FKTP dengan durasi konsultasi **5–10 menit/pasien** dan ketersediaan fasilitas laboratorium yang bervariasi antara Puskesmas dasar dan klinik/MCU lengkap.
- **Non-Pengguna (Di Luar Target):** **Pasien umum / masyarakat awam.** Aplikasi ini **bukan** alat swadiagnosis (*direct-to-consumer*) untuk mencegah kesalahan tafsir klinis dan pelanggaran batas regulasi *Software as a Medical Device (SaMD)*.

---

## 3. Batasan Ruang Lingkup & Gerbang Keselamatan (*Scope Boundaries*)

Setiap episode yang masuk ke sistem wajib melewati **Gerbang Eligibilitas & Keselamatan Deterministik** *sebelum* perhitungan risiko apa pun dijalankan. Sistem **dilarang keras** mengekstrapolasi model di luar populasi asimtomatik 30–79 tahun tanpa riwayat CVD.

```mermaid
flowchart TD
    IN["Pasien Dewasa Datang ke FKTP / CKG / MCU"] --> G1{"Ada gejala akut red-flag (nyeri dada akut >15 mnt, sesak istirahat, keringat dingin, sinkop, syok)?"}
    G1 -- "YA" --> BYP["HARD SAFETY BYPASS: Hentikan Skrining & Eskalasi Darurat IGD (PNPK SKA: EKG <=10 mnt & hs-cTn)"]
    G1 -- "TIDAK" --> G2{"Riwayat CVD terkonfirmasi (PJK, IM, stroke, gagal jantung, revaskularisasi)?"}
    G2 -- "YA" --> OOS1["OUT-OF-SCOPE: Pencegahan Sekunder (Risiko Otomatis Sangat Tinggi)"]
    G2 -- "TIDAK" --> G3{"Keluhan nyeri dada kronik stabil / suspek SKK?"}
    G3 -- "YA" --> OOS2["OUT-OF-SCOPE (Jalur Terpisah Fase 2): Pre-Test Probability SKK (ESC 2024 RF-CL & PNPK SKK)"]
    G3 -- "TIDAK" --> G4{"Usia 30-79 tahun & tidak hamil / non-kongenital berat?"}
    G4 -- "TIDAK" --> OOS3["OUT-OF-SCOPE: Evaluasi Klinis Individual oleh Dokter"]
    G4 -- "YA" --> MOD{"Panel lab dasar (lipid / eGFR) tersedia?"}
    MOD -- "TIDAK" --> T1["IN-SCOPE Tier 1: Mode Dasar (Lab-Free / Puskesmas & CKG)"]
    MOD -- "YA" --> T2["IN-SCOPE Tier 2: Mode Lengkap (Lab-Enhanced / Klinik & MCU)"]
```

| Kategori | Kondisi / Populasi | Tindakan Sistem |
|---|---|---|
| **IN-SCOPE (Masalah Utama)** | Dewasa **asimtomatik usia 30–79 tahun**, **tanpa riwayat CVD**, saat kunjungan skrining rutin / CKG / MCU / Prolanis. | Jalankan stratifikasi risiko absolut (Tier 1 *Lab-Free* atau Tier 2 *Lab-Enhanced*), tampilkan *modifiable drivers*, dan susun opsi tindak lanjut berbasis pedoman. |
| **HARD SAFETY GATE (Bypass Deterministik — Bukan ML)** | Nyeri dada akut/menekan >15 menit, sesak napas mendadak saat istirahat, keringat dingin, sinkop, atau instabilitas hemodinamik. | Hentikan seluruh kalkulator risiko & LLM. Munculkan peringatan eskalasi darurat IGD sesuai **PNPK SKA** (`Kepmenkes No. HK.01.07/MENKES/876/2026`). |
| **OUT-OF-SCOPE (Jalur Terpisah)** | 1. **Nyeri dada kronik stabil** (masuk jalur *Pre-Test Probability* **ESC 2024 RF-CL / PNPK SKK** — kandidat modul terpisah Fase 2).<br>2. **Riwayat CVD terdahulu** (pencegahan sekunder; otomatis *Very High Risk*).<br>3. **Usia <30 atau >79 tahun**, kehamilan, penyakit jantung bawaan / katup berat.<br>4. Interpretasi pencitraan/sinyal diagnostik hilir (CCTA DICOM, EKG mentah, fluoroskopi). | Tolak perhitungan melalui *eligibility gate* dan tampilkan alasan klinis serta rujukan jalur pedoman yang benar. |

---

## 4. Formulasi Keputusan, Definisi Outcome & Kontrak Input pada T₀

### 4.1 Unit Prediksi & Titik Waktu (T₀)
- **Unit Prediksi:** 1 individu dewasa eligibel pada 1 episode skrining primer / MCU.
- **Titik Waktu Prediksi (T₀):** Sesaat setelah anamnesis faktor risiko, pemeriksaan antropometri & tanda vital dasar, serta (bila tersedia) hasil laboratorium rutin FKTP diperoleh. **Tidak ada satu pun data pasca-T₀ yang boleh digunakan.**

### 4.2 Definisi Outcome & Aturan Pencegahan *Target-Proxy Bias*
- **Target Klinis Ideal (*Gold Standard*):** Kejadian kardiovaskular insiden dalam **10 tahun** (Total CVD: infark miokard / ASCVD fatal & non-fatal, stroke, serta gagal jantung — selaras dengan kerangka CKM **AHA PREVENT** dan **ESC SCORE2**).
- **Aturan Kejujuran Semantik untuk Dataset Proksi:** Apabila pada Tahap 2 (*Data Ingestion*) ketersediaan data longitudinal 10 tahun terbuka terbatas dan sebuah dataset survei *cross-sectional* dievaluasi sebagai sumber pelatihan tambahan untuk model ML eksplorasi, **sistem wajib membedakan secara tegas**:
  - Label **prevalensi potong-lintang** (*cross-sectional odds / association*) **tidak boleh** disajikan ke dokter sebagai *"probabilitas insidensi serangan jantung 10 tahun"*.
  - Estimasi risiko absolut 10 tahun yang disajikan sebagai acuan klinis utama wajib berasal dari **persamaan longitudinal tervalidasi** atau **model yang dilatih pada data longitudinal (*time-to-event*) dengan definisi *endpoint* jelas**.

### 4.3 Kontrak Input Dua Tingkat pada T₀ (Bebas dari Fitur `heart.csv`)

| Tingkat Mode | Konteks Layanan | Daftar Variabel Input pada T₀ |
|---|---|---|
| **Tier 1 — Mode Dasar (*Lab-Free*)** | Puskesmas, Posbindu/CKG, klinik tanpa panel lab hari-H | Usia (30–79 th), jenis kelamin biologis, tekanan darah sistolik (SBP), tekanan darah diastolik (DBP), status merokok, riwayat diabetes melitus (DM), status terapi antihipertensi, Indeks Massa Tubuh (IMT) / lingkar perut, tingkat aktivitas fisik mingguan *(+ riwayat keluarga PJK dini sebagai risk enhancer)*. |
| **Tier 2 — Mode Lengkap (*Lab-Enhanced*)** | Klinik Pratama/Utama berfasilitas lab, layanan MCU | Seluruh input **Tier 1** ditambah: Kolesterol Total, HDL-C *(opsional: LDL-C, trigliserida)*, status terapi statin, glukosa darah puasa / HbA1c, estimasi laju filtrasi glomerulus (**eGFR**) / kreatinin serum *(opsional: UACR)*. |

### 4.4 Daftar Fitur Terlarang (*Banned Downstream / Leakage Features*)
Fitur berikut **secara eksplisit dilarang masuk** ke model, form input, maupun kontrak API Framing A karena berasal dari prosedur diagnostik lanjutan/invasif atau fase akut:
- `ca` (jumlah pembuluh tersumbat dari fluoroskopi koroner/kateterisasi)
- `thal` (skintigrafi perfusi nuklir Thallium-201)
- `oldpeak`, `slope`, `exang`, `thalach` (hasil uji latih stres *Treadmill* ExECG)
- Citra DICOM CCTA / skor plak CCTA, hasil ekokardiografi stres, atau gelombang EKG 12-sadapan mentah
- Biomarker IGD akut (*high-sensitivity cardiac troponin* / hs-cTn serial)

### 4.5 Pemetaan Output ke 4 Jenjang Tindakan Klinis (Bukan Cutoff Biner `0.5`)
Ambang aksi diselaraskan dengan pedoman preventif modern (**2025 AHA/ACC HBP Guideline**, **2026 ACC/AHA Dyslipidemia Guideline**, **ESC SCORE2**, & **PERKI**):

| Jenjang Risiko 10 Tahun | Rentang Probabilitas | Opsi Tindak Lanjut Klinis (HCP-Reviewed) |
|---|---|---|
| **Rendah** | `< 5.0%` | Edukasi gaya hidup sehat & skrining ulang berkala (3–5 tahun). |
| **Borderline** | `5.0% – 7.4%` | Modifikasi gaya hidup terstruktur, tinjau *risk enhancers* (riwayat keluarga dini, lingkar perut, profil CKM), pemantauan lebih rapat. |
| **Menengah** | `7.5% – 19.9%` | Diskusi bersama inisiasi terapi preventif (antihipertensi bila TD ≥130/80 mmHg, pertimbangan statin intensitas sedang), lengkapi lab Tier 2 (lipid/HbA1c/eGFR). |
| **Tinggi** | `≥ 20.0%` | Intensifikasi agresif faktor risiko (statin + kontrol TD/glikemik ketat), evaluasi kerusakan organ target / EKG istirahat sesuai indikasi, pertimbangkan rujukan terarah ke Sp.JP / Sp.PD. |

---

## 5. Protokol Anti-Bias & *Data Acceptance Criteria* (Gerbang Tahap 2)

### 5.1 Enam Bias Dataset Lama (`heart.csv`) yang Wajib Dieliminasi
Setiap keputusan *Data Ingestion* pada Tahap 2 harus secara eksplisit menghindari enam bias fatal yang ditemukan pada `heart.csv` (UCI Cleveland 1988):
1. **Bias Duplikasi Ekstrem:** 723 baris duplikat (70,5%) dari hanya 302 baris unik yang memicu *data leakage* dan akurasi semu.
2. **Bias Integritas Label & Encoding:** Target `0/1` terbalik terhadap UCI asli, kode `cp` (`0↔3`) dan `thal` (`1↔2`) tertukar, serta kode *missing* (`ca=4`, `thal=0`) yang tidak dibersihkan.
3. **Bias Spektrum Populasi (*Referral Spectrum Bias*):** Prevalensi PJK **45,7%** (`138/302`) dari rujukan kateterisasi invasif — sangat tidak representatif terhadap prevalensi layanan primer (umumnya jauh lebih rendah).
4. **Bias Representasi Gender:** **68,2% pria** (`206/302`) vs 31,8% wanita (`96/302`), meningkatkan risiko *under-diagnosis* dan salah kalibrasi pada perempuan.
5. **Pergeseran Temporal (*Temporal Drift* 1988):** Kohort 1981–1984 (Detrano et al., 1989) berasal dari era pra-statin, pra-CCTA, dan pra-hs-cTn.
6. **Bias Kebocoran Hilir & Ukuran Sampel Kecil:** Menggunakan tes invasif/stres sebagai input skrining dan ukuran sampel `N = 302` yang tidak memadai untuk kalibrasi maupun audit sub-grup.

### 5.2 Enam Syarat Wajib Penerimaan Dataset (*Data Acceptance Criteria / DAC*)

Tidak ada dataset yang boleh masuk ke pipeline pemodelan sebelum lolos seluruh gerbang berikut dan terdokumentasi dalam *Dataset Card*:

| Kode | Kriteria Penerimaan | Standar Verifikasi Minimum |
|---|---|---|
| **DAC-1** | **Keselarasan Populasi & Prevalensi** | Berasal dari kohort komunitas, populasi umum, atau layanan primer/MCU (bukan kohort rujukan kateterisasi invasif atau rawat inap IGD). Prevalensi kejadian terdokumentasi dan masuk akal untuk populasi target. |
| **DAC-2** | **Ketersediaan Fitur Murni di T₀** | Fitur yang dipakai harus berada dalam kontrak **Tier 1** atau **Tier 2** (Bagian 4.3). Nol fitur dari daftar terlarang (Bagian 4.4). |
| **DAC-3** | **Integritas Label & Arah Fisiologis** | Kamus data (*data dictionary*) asli diverifikasi baris-demi-baris. Wajib lulus audit statistik arah hubungan antara fitur dan label (mis. usia, SBP, merokok, diabetes berkorelasi positif terhadap risiko; HDL/eGFR berkorelasi negatif). |
| **DAC-4** | **Ukuran Sampel & Daya Sub-Grup** | Memenuhi kecukupan *events-per-predictor* menurut panduan **TRIPOD+AI (2024)** sehingga memungkinkan kurva kalibrasi stabil serta audit terpisah pada gender (pria vs wanita) dan kelompok usia (`30–49`, `50–64`, `65–79`). |
| **DAC-5** | **Transparansi *Domain Shift* & Kesiapan Kalibrasi Lokal** | Apabila dataset berasal dari luar Indonesia (mis. kohort AS/Eropa/Asia Timur), keterbatasan *ethnic/geographic shift* **wajib dicatat terbuka** di dokumentasi/UI, serta wajib disiapkan mekanisme *recalibration* (*intercept/slope*) dan pembanding regional (**ESC SCORE2 Asia-Pacific** & **JAKVAS**). |
| **DAC-6** | **Deduplikasi Entitas & Validasi Bebas *Leakage*** | Deduplikasi dilakukan di level entitas pasien *sebelum* pembagian data (*stratified split* / *temporal split*). Seluruh transformasi (imputasi, *encoding*, *scaling*, seleksi fitur, kalibrasi probabilitas) wajib dijalankan **di dalam lipatan *nested CV***. |

---

## 6. Matriks Biaya Kesalahan & Kriteria Keberhasilan (*TRIPOD+AI* & *PROBAST+AI*)

### 6.1 Analisis Asimetri Biaya Kesalahan
- **False Negative (Risiko Menengah–Tinggi Dinilai Rendah):** Pasien kehilangan jendela pencegahan 5–10 tahun hingga mengalami kejadian katastropik (IM, stroke, gagal jantung), memperberat klaim BPJS. *Mitigasi:* jaga akurasi kalibrasi dan sensitivitas/NPV tinggi pada batas *rule-out* `<5%`, disertai audit khusus sub-grup **wanita** dan **dewasa muda**.
- **False Positive (Risiko Rendah Dinilai Tinggi):** *Over-medicalization* (terapi statin/antihipertensi tak perlu), kecemasan pasien, *over-referral* ke Sp.JP, dan *alert fatigue* di FKTP. *Mitigasi:* evaluasi keseimbangan menggunakan **Decision Curve Analysis (Net Benefit)** dan *Number Needed to Evaluate/Treat*, bukan sekadar memaksimalkan Recall tanpa batas.

### 6.2 Target Keberhasilan Terukur (Dikunci Sebelum Pemodelan)

| Dimensi | Metrik & Ambang Keberhasilan |
|---|---|
| **1. Kalibrasi (*Prioritas Utama*)** | Rasio *Observed/Expected* (`O:E`) `0.90–1.10`; *Calibration Slope* `0.85–1.15`; kurva kalibrasi fleksibel (**LOESS/spline**); **Brier Score** & **ICI** dilaporkan *out-of-fold* dan (bila tersedia) pada validasi eksternal. |
| **2. Diskriminasi** | **AUROC** realistis populasi umum (**`≥ 0.75 – 0.82`** dengan 95% CI DeLong/bootstrap; curigai kebocoran bila >0.95) — wajib dibandingkan *head-to-head* terhadap *baseline* persamaan klinis standar, disertai **AUPRC**. |
| **3. Utilitas Klinis** | **Net Benefit positif** pada *Decision Curve Analysis (DCA)* di seluruh rentang ambang tindakan klinis **`5% – 20%`**, mengungguli strategi *"Treat All"* dan *"Treat None"*. |
| **4. Keadilan (*Fairness*)** | Metrik AUROC, kalibrasi (`O:E`), dan sensitivitas wajib dilaporkan terpisah (*disaggregated*) per **gender (pria vs wanita)** dan **kelompok usia (`30–49`, `50–64`, `65–79`)** dengan disparitas terkendali. |
| **5. Kebenaran Fisiologis** | **100% lulus** *automated clinical sanity/monotonicity tests* pada CI (meningkatkan usia, SBP, perokok aktif, diabetes, atau menurunkan HDL/eGFR menaikkan/menjaga arah risiko secara fisiologis). |
| **6. Operasional & UX Klinis** | Seluruh input wajib tersedia di FKTP/MCU; waktu pengisian manual `< 60 detik` (atau otomatis via payload FHIR R4); setiap estimasi menampilkan **faktor risiko dominan yang dapat dimodifikasi** (*modifiable drivers*) beserta rujukan pedoman yang dapat diverifikasi independen. |

---

## 7. Batasan Arsitektur, Interoperabilitas, Privasi & Regulasi

1. **Pemisahan Tegas *Deterministic Risk Engine* vs. *LLM Layer*:**
   - **LLM dilarang keras menghitung skor atau probabilitas risiko.** Seluruh kalkulasi dijalankan secara deterministik oleh persamaan klinis tervalidasi dan/atau model ML terkalibrasi terkunci.
   - Lapisan LLM hanya menyintesis komunikasi klinis dan edukasi preventif yang **terikat pada pedoman (*guideline-grounded*)** dengan sitasi wajib (AHA/ACC, ESC, PERKI, PNPK Kemenkes), *schema* terstruktur (Pydantic), *hard red-flag bypass* untuk kasus akut, serta *fallback* aturan deterministik.
2. **Kesiapan Interoperabilitas (SATUSEHAT / HL7 FHIR R4):**
   - Skema data internal wajib mudah dipetakan ke sumber daya **HL7 FHIR R4** standar nasional **SATUSEHAT**: `Patient`, `Observation` (**LOINC** untuk TD, lipid, HbA1c, eGFR, IMT), `Condition` (**ICD-10 / SNOMED-CT**), dan `RiskAssessment` (dengan jejak *audit* `AuditEvent` & `Provenance`).
3. **Kepatuhan Privasi Data (UU PDP No. 27 Tahun 2022):**
   - Data kesehatan diklasifikasikan sebagai **Data Pribadi Spesifik** (Ps. 4(2)(a)). Wajib menerapkan *privacy-by-design*: **nol PII** dikirim ke API LLM eksternal lintas batas (Ps. 56), prinsip minimisasi data, dokumentasi kesiapan **DPIA** (Ps. 34), dan *disclaimer* pemrosesan data yang transparan.
4. **Batas Regulasi Perangkat Lunak Kesehatan:**
   - Posisi rilis awal adalah **prototipe riset / edukasi berbasis bukti khusus tenaga kesehatan (*HCP-facing*)**, bukan produk diagnostik komersial.
   - Sesuai **FDA CDS Guidance (revisi Jan 2026)**, kalkulator ML penebak risiko penyakit *black-box* tidak memenuhi syarat *Non-Device CDS* kecuali logika dan dasarnya dapat ditinjau independen oleh klinisi (oleh sebab itu *baseline* persamaan terbuka seperti PREVENT/SCORE2/JAKVAS harus ditampilkan berdampingan secara transparan).
   - Untuk adopsi klinis nyata di Indonesia, jalur legalitas berada di bawah **Kemenkes RI — Ditjen Farmalkes** (**bukan BPOM**) dan **Kemenkes Regulatory Sandbox** (`KMK No. HK.01.07/MENKES/1280/2023`).

---

## 8. Kontrak Handoff ke Tahap 2 (*Solution Design & Data Ingestion*)

> [!TIP]
> Seluruh keputusan pada Tahap 2 wajib merujuk balik ke Bagian 3–7 dokumen ini. Item di bawah ini merupakan agenda eksekusi berurutan selanjutnya.

1. **Audit & Pemilihan Sumber Data (*Data Ingestion*):** Evaluasi kandidat dataset terbuka modern (mis. NHANES, Framingham terbuka, BRFSS, atau kohort epidemiologi komunitas Asia/global yang sah secara lisensi) menggunakan checklist **DAC-1 s.d. DAC-6**. Buat *Dataset Card* resmi dan tetapkan apakah data bersifat longitudinal (estimasi 10 tahun) atau proksi *cross-sectional* (pemodelan faktor risiko pendukung).
2. **Desain Arsitektur *Hybrid Risk Engine*:** Rancang kombinasi **Deterministic Guideline Baselines** (*AHA PREVENT* + *ESC SCORE2 Asia-Pacific* + *JAKVAS* untuk mode *Lab-Free*/*Lab-Enhanced*) dan **Calibrated ML Layer** (termasuk strategi *local recalibration*, *out-of-distribution gate*, serta pembandingan ketat via DCA/TRIPOD+AI).
3. **Desain Ulang Kontrak Data, Pipeline & RAG Pedoman:** Definisikan skema Pydantic/FHIR R4 (`Tier 1`, `Tier 2`, *eligibility/red-flag gate*), pipeline *leakage-free* berbasis `nested CV`, korpus RAG terstruktur (PERKI/PNPK Kemenkes/ESC/AHA), serta rencana perbaikan atau penggantian kode lama di `src/`, `app.py`, dan `tests/`.
4. **Strategi Migrasi Repositori & Penghentian `heart.csv`:** Tentukan apakah `heart.csv` lama diarsipkan ke folder `legacy/` atau diganti sepenuhnya setelah dataset v2 terverifikasi, disertai *automated CI gates* (Ruff + *clinical sanity tests* + *calibration/fairness checks*).

> [!NOTE]
> **Status Eksekusi (24 Desember 2026):** Seluruh 4 agenda handoff di atas telah **selesai dieksekusi dan diverifikasi** pada **CDSS v2.0**. Rincian hasil audit data dan pemodelan dapat dilihat di [data_availability_and_ingestion.md](./data_availability_and_ingestion.md), arsitektur dan metrik terverifikasi di [solution_design.md](./solution_design.md), serta panduan operasional lengkap di [README.md](../README.md).

