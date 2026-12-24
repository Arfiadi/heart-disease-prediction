# Audit Ketersediaan Data (DAC-1 s.d. DAC-6) & Spesifikasi Data Ingestion (v2.0)

| Metadata | Detail |
|---|---|
| **Status** | **EXECUTED & VERIFIED (CDSS v2.0)** — Pipeline dieksekusi & terverifikasi pada [dataset_card.json](../data/processed/dataset_card.json) |
| **Versi Dokumen** | v2.0 |
| **Tanggal** | 24 Desember 2026 |
| **Dokumen Terkait** | [Problem Framing Final v2.0](./problem_framing.md) · [Solution Design v2.0](./solution_design.md) · [Riset Industri 2024–2026](./industry_research.md) |
| **Basis Verifikasi** | Verifikasi langsung (23 Des 2026) pada server resmi CDC/NCHS (`wwwn.cdc.gov`, `ftp.cdc.gov`), NHLBI BioLINCC (`biolincc.nhlbi.nih.gov`), Kemenkes RI (`layanandata.kemkes.go.id`), pemrosesan langsung file XPT NHANES + LMF di memori, serta literatur PubMed/PMC. |

> [!IMPORTANT]
> **Keputusan Strategis Data Tahap 2:**  
> Tidak ada satu pun dataset publik terbuka tanpa DUA/IRB yang menyediakan *adjudicated 10-year fatal + non-fatal Total CVD* pada populasi Indonesia modern. Oleh karena itu, arsitektur data v2.0 memakai **strategi hibrida tiga lapis**:
> 1. **Acuan Klinis Utama (*Total CVD 10-Th Fatal + Non-Fatal*):** Persamaan deterministik tervalidasi skala jutaan pasien (**AHA PREVENT 2024/Oct 2026**, **ESC SCORE2 Asia-Pacific Very High-Risk**, **WHO 2019 Southeast Asia**, dan **JAKVAS Kusmana 2002**) — detail di [solution_design.md](./solution_design.md).
> 2. **Dataset Pelatihan & Validasi ML Terbuka Primer:** **CDC NHANES 1999–2018 + NCHS 2019 Public-Use Linked Mortality Files (`N = 34.269` *Clean Primary Prevention*)** — output ML wajib dilabeli jujur sebagai **10-Year Fatal CVD Mortality Risk**.
> 3. **Kalibrasi Kovariat / OOD Lokal Indonesia & Kesiapan Tahap 3:** **SKI 2023 (agregat publik)** + **RAND IFLS-5 (2014–2015)** + **NHANES 2017–2023** (*drift reference*), serta antarmuka **`BaseCohortAdapter`** untuk menyambungkan kohort terbatas (*MESA, ARIC, UK Biobank, SKI microdata, SATUSEHAT*) saat akses tersedia.

---

## 1. Matriks Evaluasi DAC-1 s.d. DAC-6 (`Pass` / `Conditional` / `Fail`)

| Kandidat Dataset | Akses Otomatis (Tanpa IRB/DUA) | Tipe Outcome | DAC-1 (Populasi & Prevalensi) | DAC-2 (Fitur Murni T₀) | DAC-3 (Integritas Label & Arah) | DAC-4 (Sampel & Daya Sub-grup) | DAC-5 (Domain Shift & Kalibrasi ID) | DAC-6 (Deduplikasi & Bebas Leakage) | Status Keseluruhan |
|---|---|---|---|---|---|---|---|---|---|
| **1. CDC NHANES (1999–2018) + NCHS 2019 Public-Use LMF** | **Ya** (Public Domain, direct HTTPS/FTP) | Longitudinal *time-to-event* (**Fatal CVD only**, maks 20,8 th) | **PASS** (Komunitas AS; eksklusi CVD lama bersih via `MCQ160B–F`) | **PASS** (100% Tier 1 + Tier 2 lengkap, nol fitur terlarang) | **CONDITIONAL** (*Fatal CVD only*; perturbasi sintetik NCHS pada subset kecil) | **PASS** (`N=34.269`, 960 CVD deaths; 48,3% M / 51,7% F; 3 strata usia penuh) | **CONDITIONAL** (Kohort AS; 2.061 NH-Asian 2011–18; wajib rekalibrasi ID) | **PASS** (`SEQN` unik 1 orang = 1 baris; mendukung *temporal split* antar siklus) | **PRIMARY OPEN ML DATASET (CONDITIONAL — label: 10-Yr Fatal CVD)** |
| **1b. CDC NHANES 2017–Mar 2020 & Aug 2021–Aug 2023** | **Ya** (Public Domain, direct HTTPS) | **Tidak ada LMF publik** (*cross-sectional*) | **PASS** (Komunitas AS terkini; `N=5.772` & `4.377` CleanPP) | **PASS** (Tier 1 & Tier 2 lengkap + `BPXO` osilometrik) | **FAIL** (Untuk target 10-th; tanpa linkage mortalitas publik) | **PASS** (Distribusi kovariat) | **CONDITIONAL** (AS; `790` & `247` NH-Asian) | **PASS** (`SEQN` unik) | **AUXILIARY ONLY** (Kovariat modern / *drift reference*, bukan training 10-th) |
| **2. Framingham Teaching (`frmgham2.csv`, BioLINCC)** | **Tidak** (Resmi wajib NIH RAS + email institusi + PI senior per `NOT-OD-25-083`) | Longitudinal *time-to-event* (Fatal + Non-fatal CVD, 24 th) | **CONDITIONAL** (Komunitas, namun era **1956–1980-an**, 99%+ kulit putih, merokok 60,4% pria) | **FAIL** (`HDLC` & `LDLC` **100% hilang** di Period 1 & 2; nol eGFR, HbA1c, statin, waist) | **FAIL** (NHLBI eksplisit melarang publikasi akibat **permutasi/anonimisasi**) | **CONDITIONAL** (`N=4.434`, 1.157 CVD; Period 3 ber-HDL hanya `N=3.027` usia tua) | **FAIL** (Pergeseran temporal 60–70 th + rasial ekstrem vs Indonesia 2026) | **CONDITIONAL** (3 baris/orang `RANDID`; rawan *leakage* bila split per baris) | **FAIL / NOT RECOMMENDED** (Dilarang untuk model klinis) |
| **3. RAND IFLS-5 (2014–2015)** | **Tidak otomatis** (Gratis tanpa IRB/DUA, wajib registrasi & login RAND; CloudFront blokir scraping) | *Cross-sectional* (*self-report* CVD; tanpa *adjudicated* 10-th) | **PASS** (83% populasi Indonesia, 13 provinsi, `N=50.148` / ~36.381 dewasa) | **CONDITIONAL** (BP terukur 3× Omron, IMT, lingkar perut, rokok, **DBS HbA1c** subsampel; **nol lipid panel/eGFR/UACR**) | **FAIL** (Untuk 10-th insiden; CVD hanya *self-report* prevalensi potong-lintang) | **PASS** (Untuk profil kovariat & prevalensi faktor risiko ID) | **PASS** (Populasi Indonesia asli — *zero geographic shift*) | **PASS** (`pidlink` unik; struktur rumah tangga perlu *group split*) | **SECONDARY REFERENCE (INDONESIA)** — *OOD bounds & local prevalence reference* |
| **4. CDC BRFSS (2022–2025)** | **Ya** (Public Domain, direct HTTPS ZIP) | *Cross-sectional* (*self-report* telepon) | **CONDITIONAL** (Populasi umum AS, namun bias kesadaran *self-report*) | **FAIL** (**Nol pengukuran objektif**: tanpa SBP/DBP, lipid, HbA1c, FPG, eGFR; modul HTN/kolesterol hilang di tahun genap 2022 & 2024) | **FAIL** (Prevalensi *self-report* `CVDINFR4/CVDCRHD4/CVDSTRK3`, bukan insiden) | **PASS** (`N=356k–457k`/tahun) | **FAIL** (AS + bias wawancara telepon) | **PASS** (1 baris/responden per tahun) | **FAIL / REJECT** (Tidak memenuhi kontrak T₀ maupun target longitudinal) |
| **5. Kaggle `cardio_train.csv` (70.000 baris)** | **Ya** (Mirror publik tidak resmi) | Tidak terdokumentasi (*case-control/cross-sectional* 50:50) | **FAIL** (Provenansi klinis gelap; prevalensi buatan **49,97%**; usia maks 64,9 th) | **FAIL** (Kolesterol & glukosa kasar 1–3; nol HDL, LDL, HbA1c, eGFR, DM, obat, waist, eksklusi CVD lama) | **FAIL** (Korupsi ekstrem: `ap_hi` −150 s.d. 16.020, `ap_lo` −70 s.d. 11.000, >1.200 `ap_lo≥ap_hi`, tinggi 55 cm, berat 10 kg) | **FAIL** (Strata usia `65–79` **kosong total**; bias gender 65%:35% kode ambigu) | **FAIL** (Asal geografis/klinis tak terverifikasi) | **FAIL** (Tanpa ID entitas klinis; baris duplikat) | **HARD FAIL / DISQUALIFIED** (Dilarang keras masuk pipeline; mengulang cacat `heart.csv`) |
| **6. Kohort *Restricted Gold-Standard* (`ARIC`, `MESA`, `JHS`, `UK Biobank`, `SKI 2023 microdata`)** | **Tidak** (Butuh IRB / DUA / RMDA / biaya UKB / surat resmi Pusdatin Kemenkes) | **ARIC/MESA/JHS/UKB:** Longitudinal *adjudicated* fatal+non-fatal CVD.<br>**SKI 2023:** *Cross-sectional* nasional ID | **PASS** | **PASS** (CKM penuh: lipid, HbA1c, eGFR, UACR, obat) | **PASS** (Adjudikasi rekam medis/RS + registri kematian; SKI 2023 untuk prevalensi ID) | **PASS** (`MESA 6,8k`, `ARIC 15,8k`, `JHS 3,9k`, `UKB 500k`) | **CONDITIONAL** (`MESA` punya 11% Asia-Tionghoa; `SKI 2023` = 100% Indonesia) | **PASS** | **PHASE 3 PLUGGABLE TARGET** (Disiapkan via `BaseCohortAdapter`) |

### Alasan Penolakan Ringkas atas Kandidat Non-Terpilih
- **Framingham Teaching (`frmgham2.csv`):** Akses resmi dibatasi `NIH NOT-OD-25-083` (email institusional + PI senior); dokumentasi resmi (`FHS_Teaching_Longitudinal_Data_Documentation_2021a.pdf`) menyatakan dataset telah dipermutasi sehingga **tidak layak untuk publikasi**; `HDLC`/`LDLC` **100% hilang** di Period 1 (`NMiss=4.434`) & Period 2 (`NMiss=3.930`), baru ada di Period 3 (`N=3.027`, usia tua dengan *survivor bias* 12 tahun); era 1956–1980-an (merokok pria 60,4%, obat HTN 2,2% pria).
- **CDC BRFSS (2022–2025):** Jumlah besar (`445.132` s.d. `356.158` baris/tahun), namun 100% wawancara telepon *self-report* tanpa pengukuran TD/lab objektif; variabel `BPHIGH6`, `BPMEDS1`, `TOLDHI3`, dan `CHOLMED3` absen pada tahun genap 2022 & 2024.
- **Kaggle `cardio_train.csv`:** Tidak memiliki provenansi klinis, prevalensi buatan 49,97%, nol pasien usia 65–79, serta korupsi ekstrem (`ap_hi` −150 hingga 16.020 mmHg, `ap_lo` −70 hingga 11.000 mmHg, >1.200 baris `ap_lo ≥ ap_hi`).

---

## 2. Spesifikasi Ingesti Sumber Data Terpilih: CDC NHANES (1999–2018) + NCHS 2019 Public-Use LMF

### 2.1 Sumber Unduhan Resmi & Status Linkage Mortalitas (Diverifikasi 23 Des 2026)
- **Lisensi:** *Public Domain* Pemerintah Federal AS (bebas DUA/IRB, dapat diunduh programatik via HTTPS/FTP tanpa autentikasi).
- **URL Survei XPT (10 siklus 1999–2018 + 2 siklus *auxiliary*):**
  - `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{BeginYear}/DataFiles/{FILE}.xpt` (contoh: `DEMO_J.xpt`, `P_DEMO.xpt`, `DEMO_L.xpt`).
- **URL Public-Use Linked Mortality Files (LMF, *fixed-width* ASCII):**
  - `https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_{YYYY}_{YYYY}_MORT_2019_PUBLIC.dat`
- **Status Linkage NCHS Terbaru (pembaruan resmi CDC 7 Juli 2026):**
  - **2019 Public-Use LMF** (follow-up s.d. **31 Desember 2019**): **100% publik**, mencakup NHANES **1999–2018** (10 siklus).
  - **2022 LMF Update** (follow-up s.d. **31 Desember 2022**, mencakup siklus 2017–Mar 2020): berstatus ***Restricted-Use Only*** (hanya di jaringan *NCHS Research Data Center / RDC*).
  - **NHANES Aug 2021–Aug 2023 (`*_L.xpt`):** belum memiliki *mortality linkage*.

### 2.2 Corong Kohort & Jumlah Sampel Terverifikasi (`CleanPP`)

Perhitungan langsung atas seluruh 10 siklus XPT + LMF 1999–2018:

| Tahap Filter Ingesti | Kriteria Teknis | Jumlah Peserta (`N`) |
|---|---|---:|
| Total peserta NHANES 1999–2018 | Gabungan 10 siklus | `101.316` |
| Rentang usia dewasa target | `30 ≤ RIDAGEYR ≤ 79` | `41.267` |
| *Mortality-linkage eligible* | `ELIGSTAT == 1` (99,7%) | `41.151` |
| Pemeriksaan MEC & non-hamil | `RIDSTATR == 2` dan `RIDEXPRG != 1` | `38.927` *(sebelum eksklusi CVD)* |
| **Eksklusi Pencegahan Sekunder** | Menyingkirkan **`4.658`** pasien dengan `MCQ160B–F == 1` atau tidak diketahui (HF, PJK, angina, IM, stroke) | **—** |
| **Kohort Primer Bersih (`CleanPP` 1999–2018)** | Seluruh 5 item `MCQ160B–F == 2` (No), *survival follow-up* maks 249 bln (20,8 th) | **`34.269`** |

**Rincian Sub-Grup & Event (`CleanPP` 1999–2018, `N = 34.269`):**
- **Gender:** Pria **`16.567` (48,3%)** · Wanita **`17.702` (51,7%)**.
- **Strata Usia:** `30–49` = **`16.418` (47,9%)** · `50–64` = **`10.997` (32,1%)** · `65–79` = **`6.854` (20,0%)**.
- **Etnis Asia (2011–2018, `RIDRETH3 == 6`):** **`2.061`** peserta *Non-Hispanic Asian*.
- **Kejadian Kematian (*Competing-Risk Endpoints*):**
  - Total kematian semua sebab: **`3.884`**
  - **Kematian CVD (`event_code = 1`):** **`960`** (**`774`** Penyakit Jantung [`UCOD_LEADING = 001`] + **`186`** Serebrovaskular/Stroke [`UCOD_LEADING = 005`]) — **`562`** kematian CVD terjadi dalam horizon `≤ 120` bulan.
  - **Kematian Non-CVD Bersaing (`event_code = 3`):** **`2.924` (75,3% dari seluruh kematian!)** → **wajib pemodelan *competing-risk* (*Fine-Gray* / *cause-specific* Cox / *IPCW*)**.
- **Subkohort 10 Tahun Penuh Tanpa Sensor Administratif (1999–2008, 5 siklus ≥120 bln per 31 Des 2019):** **`N = 15.583`** (`7.675` pria / `7.908` wanita), **`369` kematian CVD 10-th (`2,37%`)** (`292` jantung + `77` stroke; `217` pria [2,83%] vs `152` wanita [1,92%]; per usia: `30–49` = `46`, `50–64` = `88`, `65–79` = `235`), dan **`1.549`** kematian semua sebab (`9,94%`). *(Siklus 2009–2010 menambah `N = 4.084` dengan follow-up 108–135 bln & `71` kematian CVD `≤ 120` bln).*
- **Siklus *Auxiliary* Modern (tanpa LMF publik):** `2017–Mar 2020` (`N = 15.560`, **`CleanPP = 5.772`**, `790` NH-Asian) & `Aug 2021–Aug 2023` (`N = 11.933`, **`CleanPP = 4.377`**, `247` NH-Asian).

### 2.3 Skema Parsing Fixed-Width LMF (`R_ReadInProgramAllSurveys.R`)
| Kolom | Nama Variabel | Kode / Definisi |
|---|---|---|
| `1–6` | `SEQN` | ID unik peserta (kunci join 1:1 ke file XPT) |
| `15` | `ELIGSTAT` | `1` = Eligible untuk linkage mortalitas |
| `16` | `MORTSTAT` | `0` = Hidup (*assumed alive*), `1` = Meninggal (*assumed deceased*) |
| `17–19` | `UCOD_LEADING` | **`001`** = *Diseases of heart* (`I00–I09, I11, I13, I20–I51`), **`005`** = *Cerebrovascular* (`I60–I69`) |
| `20` | `DIABETES` | Flag *Multiple Cause of Death* (MCOD) diabetes |
| `21` | `HYPERTEN` | Flag MCOD hipertensi |
| `43–45` | `PERMTH_INT` | *Person-months* follow-up dari tanggal wawancara |
| `46–48` | `PERMTH_EXM` | *Person-months* follow-up dari tanggal pemeriksaan MEC *(basis T₀)* |

> **Catatan Parsing Aktual:** File `.dat` NCHS 2019 publik menghilangkan spasi akhir pada sebagian baris sehingga panjang baris berkisar **46–48 karakter**. Parser pada `src/data/nhanes_harmonizer.py` menangani baris pendek secara aman (`len(line) > 42` / `len(line) > 45`) sehingga tidak ada baris peserta yang terbuang.

### 2.4 Pemetaan Fitur T₀ & Peringatan Subsampel Puasa

| Variabel Kanonis | Tier | Sumber NHANES | Kelengkapan `CleanPP` (2007–08 / 2017–18) | Aturan Ekstraksi & Harmonisasi |
|---|---|---|---|---|
| `age_years` | T1 | `RIDAGEYR` | `100%` | Filter `30–79` |
| `sex` | T1 | `RIAGENDR` | `100%` | `1 → male`, `2 → female` |
| `sbp_mmhg`, `dbp_mmhg` | T1 | `BPXSY1–3`/`BPXDI1–3` (1999–2016) · `BPXOSY1–3`/`BPXODI1–3` (2017–23) | `~93–96%` | Rerata pembacaan valid (buang `dbp == 0`); catat flags transisi merkuri → osilometrik (`2017+`) |
| `bmi_kg_m2` | T1 | `BMXBMI` | `98,8–98,9%` | Batas valid klinis `18,5–39,9` untuk PREVENT (simpan nilai asli di kolom kanonis) |
| `waist_cm` | T1 | `BMXWAIST` | `95,0–95,4%` | Sentimeter |
| `smoking_status` | T1 | `SMQ020` + `SMQ040` | `~99,9%` | *Structural skip*: bila `SMQ020 == 2` (*never <100 cig*), isi `never` (bukan `NaN`) |
| `diabetes_hx` | T1 | `DIQ010` | `100%` | `1 → 1`, `2/3 → 0` (simpan *borderline* sebagai flag terpisah bila diperlukan) |
| `bp_meds` | T1 | `BPQ050A` + `RXQ_RX` | `~99,8%` | *Structural skip*: bila `BPQ020 == 2` (tidak pernah HTN), isi `0`; lengkapi kelas antihipertensi dari `RXQ_RX` |
| `physical_activity` | T1 | `PAQ605–PAQ665` (GPAQ 2007+) · `PAQ`/`PAQIAF` (1999–2006) | `100%` (2007+) | Harmonisasi ke kategori `{sedentary, low, moderate, high}` (selaras skema Pydantic & JAKVAS) |
| `family_hx_early_cvd` | T1 *(enhancer)* | `MCQ300C` | `98,2–98,8%` | Riwayat keluarga dekat serangan jantung `<50` th |
| `total_chol_mg_dl` | T2 | `LBXTC` (*Full MEC*) | **`93,9–94,4%`** | File `LAB13`/`L13_B`/`L13_C` (1999–04) → `TCHOL_*` (2005+) |
| `hdl_chol_mg_dl` | T2 | `LBDHDL` (99–02) · `LBXHDD` (03–04) · `LBDHDD` (05+) | **`93,9–94,4%`** | *Full MEC* — harmonisasi nama variabel wajib lintas siklus |
| `hba1c_pct` | T2 | `LBXGH` (*Full MEC*) | **`94,7–95,6%`** | File `LAB10`/`L10_B`/`L10_C` → `GHB_*` |
| `creatinine_mg_dl` → `egfr_ckdepi2021` | T2 | `LBXSCR` (`LBDSCR` pada `2001–2002` `L40_B.xpt`) | **`93,5–94,1%`** | Koreksi kalibrasi CDC terpasang di harmonizer: `1999–2000` (`LAB18`) = `1.013 * x + 0.147`; `2005–2006` (`BIOPRO_D`) = `0.978 * x - 0.016`; lalu hitung CKD-EPI 2021 |
| `uacr_mg_g` | T2 *(opt)* | `URXUMA` / `URXUCR` (`URDACT` 2009+) | **`97,7–98,2%`** | `100 × URXUMA / URXUCR` (mg/g) |
| `statin_use` | T2 | `BPQ100D` + `RXQ_RX` | Full sample | Ekstraksi flag statin dari pertanyaan `BPQ100D` & tabel obat HMG-CoA reductase `RXQ_RX` |
| `fpg_mg_dl`, `ldl_chol_mg_dl`, `triglycerides_mg_dl` | T2 *(opsional)* | `LBXGLU`, `LBDLDL`, `LBXTR` | **Hanya `44,6–46,1%`** | **KRUSIAL:** Hanya diukur pada **subsampel puasa pagi (~separuh MEC)**! Jangan jadikan fitur wajib inti Tier 2 agar tidak memangkas 54% data |

> [!TIP]
> **Hasil Audit Arah Biologis (DAC-3 — `data/processed/dataset_card.json`):** **PASS (6/6 faktor)** pada horizon ≤120 bulan (`N = 18.388` dievaluasi, `562` kejadian fatal CVD): `age_years` (`r = +0.1635`), `sbp_mmhg` (`r = +0.1076`), `smoking_current` (`r = +0.0210`), `diabetes_hx` (`r = +0.0919`), `hdl_chol_mg_dl` (`r = -0.0091`), dan `egfr_ckdepi2021` (`r = -0.1144`).

> [!CAUTION]
> **Aturan Kejujuran Semantik & Keterbatasan NCHS Publik:**  
> 1. **Fatal CVD ONLY ≠ Total CVD:** Public-use LMF tidak merekam infark miokard non-fatal, stroke non-fatal, atau rawat inap gagal jantung (`2,37%` fatal 10-th vs ~3–4× lipat untuk Total CVD). Seluruh tampilan UI, laporan, dan API untuk lapisan ML NHANES **wajib dilabeli `10-Year Fatal CVD Mortality Risk`**, **dilarang** diklaim sebagai insidensi Total CVD.  
> 2. **Perturbasi Privasi NCHS:** Sebagian kecil record meninggal di LMF publik mengalami substitusi sintetik pada waktu follow-up atau `UCOD_LEADING` (status vital `MORTSTAT` tidak diubah).  
> 3. **Bobot Survei Kompleks:** Sertakan `WTMEC2YR` (normalisasi `÷ 10` saat menggabungkan 10 siklus), `SDMVPSU`, dan `SDMVSTRA` dalam analisis deskriptif/kalibrasi populasi agar mencerminkan prevalensi populasi umum AS.  
> 4. **Domain Shift AS → Indonesia:** Perbedaan etnis, prevalensi obesitas, dan penetrasi statin wajib ditampilkan transparan di UI bersama perbandingan skor regional (**ESC SCORE2 Asia-Pacific Very High-Risk**).

---

## 3. Strategi Kalibrasi Lokal Indonesia & Data Sekunder

| Sumber Data | Peran Spesifik dalam Sistem v2.0 | Mekanisme Ingesti | Batasan yang Dicatat |
|---|---|---|---|
| **SKI 2023 (Agregat Publik Kemenkes RI)** | Referensi prevalensi faktor risiko nasional (mis. hipertensi `30,8%`), validasi kewajaran *baseline risk* populasi Indonesia | Tabel konfigurasi YAML/JSON terversi di `data/reference/` (dengan sitasi resmi) | Hanya agregat; microdata individu butuh izin Pusdatin |
| **RAND IFLS-5 (2014–2015)** | **Referensi distribusi kovariat Indonesia**, batas *Out-of-Distribution (OOD)* (SBP, IMT, lingkar perut, merokok, DBS HbA1c), dan audit *covariate shift* AS vs ID | Registrasi gratis manual 1× di portal RAND → unduh lokal → skrip verifikasi SHA-256 (`Ifls5ReferenceAdapter`) | Tanpa panel lipid, eGFR, UACR, maupun outcome 10-th teradjudikasi |
| **NHANES `2017–2023` (`CleanPP N=10.149`)** | Referensi *temporal covariate drift* modern (termasuk era pengukuran osilometrik `BPXO`) terhadap data pelatihan 1999–2014 | Unduhan otomatis HTTPS dari CDC (sama seperti adapter NHANES utama) | Tanpa LMF publik; **bukan** data pelatihan outcome |
| **Kalibrasi Mortalitas Regional (WHO GHE / SCORE2-AP)** | Jangkar laju kejadian regional Indonesia (**Very High-Risk: `≥300` kematian CVD / 100.000 jiwa**) untuk pembandingan kalibrasi lintas region | Ditanamkan deterministik di `src/baselines/score2_ap.py` & `who2019_sea.py` | Perlu rekalibrasi ulang bila kohort longitudinal lokal tersedia |

---

## 4. Canonical Survival Schema, Pipeline Ingesti & Penghentian `heart.csv`

### 4.1 Pipeline Ingesti Terotomatisasi & *Pluggable Adapter*

```mermaid
flowchart LR
    A1["NHANESAdapter (Auto HTTPS/FTP 1999-2018 + 2019 LMF)"] --> V["Schema, Unit & Clinical Range Validator"]
    A2["Future Adapters: MESA / ARIC / UKB-RAP / SKI-2023 / SATUSEHAT FHIR"] -. "Tahap 3 (DUA/IRB)" .-> V
    R1["Reference Loaders: IFLS-5 & NHANES 2017-2023"] --> OOD["Covariate Shift & OOD Envelope Builder"]
    V --> H["Cross-Cycle Harmonizer (HDL, LBXSCR 1999-00, BPX/BPXO, Structural Skips)"]
    H --> D["DAC-3 Directionality Audit & Entity Deduplication (SEQN)"]
    D --> P[("Canonical Parquet Store + dataset_card.json + Checksums")]
    OOD --> P
```

### 4.2 Skema Kanonis (`Canonical Primary-Prevention Survival Schema`)
Seluruh adapter (`BaseCohortAdapter`) **wajib** menghasilkan tabel Parquet dengan kontrak kolom standar (selaras **HL7 FHIR R4 / LOINC**):

- **Metadata & Tracking:** `record_id` (`SEQN`/`pidlink`/pseudonym), `cohort_source` (`nhanes_1999_2018`, `mesa`, `satusehat_pilot`, dst.), `cycle_id`, `race_ethnicity`, `survey_weight`, `psu`, `strata`.
- **Fitur T₀ Tier 1 (*Lab-Free*):** `age_years`, `sex` (`male`/`female`), `sbp_mmhg`, `dbp_mmhg`, `bmi_kg_m2`, `waist_cm`, `smoking_status` (`never`/`former`/`current`), `diabetes_hx` (`0`/`1`), `bp_meds` (`0`/`1`), `physical_activity` (`sedentary`/`low`/`moderate`/`high`), `family_hx_early_cvd` (`0`/`1`/null).
- **Fitur T₀ Tier 2 (*Lab-Enhanced*):** `total_chol_mg_dl`, `hdl_chol_mg_dl`, `hba1c_pct`, `creatinine_mg_dl`, `egfr_ckdepi2021`, `statin_use` (`0`/`1`), `uacr_mg_g` (opsional), `ldl_chol_mg_dl` (opsional), `triglycerides_mg_dl` (opsional), `fpg_mg_dl` (opsional).
- **Kolom Outcome Survival (*Competing-Risk Ready*):**
  - `followup_months` (numerik ≥ 0; NHANES: `PERMTH_EXM`)
  - `event_code` (integer): `0` = *censored/alive*, `1` = *fatal_cvd* (`001`/`005`), `2` = *nonfatal_cvd* (untuk kohort Tahap 3 seperti MESA/ARIC/UKB), `3` = *competing_non_cvd_death*.
- **Larangan Eksplisit:** Validator skema menolak dataset apa pun yang mengandung kolom terlarang (`ca`, `thal`, `oldpeak`, `slope`, `exang`, `thalach`, `hs_ctn`, `ccta_*`).

### 4.3 Status Penghentian `heart.csv` Lama (✅ Selesai — 24 Desember 2026)
1. Tidak ada satu pun modul v2 (`src/core/`, `src/baselines/`, `src/data/`, `src/models/`, `src/rag/`, `src/services/`, `src/api/`, `src/ui/`) yang memuat `heart.csv` atau `heart_disease_artifacts.pkl`.
2. Seluruh berkas v1 (`heart.csv`, `heart_disease_artifacts.pkl`, skrip & notebook lama, serta `test_model_v1.py`) telah diarsipkan ke [`legacy/`](../legacy/README.md), *snapshot* utuh tersimpan di tag Git **`v1-legacy-uci`** (`db219aa`), dan status deprekasi telah didokumentasikan tegas pada [README.md](../README.md).
