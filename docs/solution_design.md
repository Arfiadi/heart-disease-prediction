# Solution Design Arsitektur CDSS v2.0
## Primary Care Cardiovascular Risk Stratification & Preventive Follow-Up CDSS

| Metadata | Detail |
|---|---|
| **Status** | **IMPLEMENTED & VERIFIED (CDSS v2.0)** — Seluruh Milestone 3.1 s.d. 3.4 selesai dan terverifikasi |
| **Versi Dokumen** | v2.0 |
| **Tanggal** | 24 Desember 2026 |
| **Dokumen Terkait** | [Problem Framing Final v2.0](./problem_framing.md) · [Audit Data & Ingestion v2.0](./data_availability_and_ingestion.md) · [Riset Industri 2024–2026](./industry_research.md) |
| **Cakupan** | Dewasa asimtomatik 30–79 tahun tanpa riwayat CVD di FKTP/CKG/MCU (*HCP-facing*), dengan mode *Tier 1 Lab-Free* & *Tier 2 Lab-Enhanced* |

> [!IMPORTANT]
> **Prinsip Desain Utama:**  
> 1. **Pemisahan Tegas Engine:** *Deterministic Clinical Baselines* (Total CVD 10-th) **dipisahkan** dari *Calibrated Competing-Risk ML Layer* (NHANES 10-Yr Fatal CVD), dan **keduanya dipisahkan** dari *Guideline-Grounded LLM Layer* (yang dilarang menghitung angka risiko).  
> 2. **Zero Silent Failure & Verifiability:** Setiap estimasi menyertakan sumber persamaan/versi, rentang regional Indonesia vs AS, faktor pendorong yang dapat dimodifikasi, serta *audit trail* selaras **HL7 FHIR R4 / SATUSEHAT**.

---

## 1. Arsitektur Sistem End-to-End (*Decoupled Core, Dual Interface, FHIR R4-Ready*)

```mermaid
flowchart LR
    UI["Clinician Input: Streamlit Cockpit / FastAPI REST / FHIR R4 Bundle"] --> L0["Layer 0: Eligibility, Acute Red-Flag Bypass & OOD Gate"]
    L0 -- "Red-Flag SKA Akut" --> ESC["Deterministic Emergency Banner (PNPK SKA: EKG <=10 mnt & hs-cTn)"]
    L0 -- "Pencegahan Sekunder / SKK" --> OOS["Explicit Out-of-Scope Notice (Jalur Terpisah)"]
    L0 -- "Eligibel (Tier 1 / Tier 2)" --> L1A["Layer 1A: Deterministic Clinical Baselines (JAKVAS, WHO 2019 SEA, PREVENT, SCORE2-AP)"]
    L0 -- "Eligibel (Tier 1 / Tier 2)" --> L1B["Layer 1B: Calibrated Competing-Risk ML (NHANES 10-Yr Fatal CVD, skops/ONNX)"]
    L1A --> L2["Layer 2: Exact Modifiable What-If Simulator & Probability-Space SHAP"]
    L1B --> L2
    L2 --> L3["Layer 3: Guideline Hybrid RAG + Gemini 3.8 Flash + Pydantic Guardrails / Fallback"]
    L3 --> L4["Layer 4: FHIR R4 RiskAssessment Mapper + Immutable AuditEvent / Provenance (JSONL)"]
    L4 --> OUT["Clinician Cockpit & Exportable Clinical Summary (HITL Review)"]
```

---

## 2. Layer 0: Gerbang Eligibilitas, Deteksi OOD & *Hard Acute Safety Bypass*

Seluruh validasi dieksekusi deterministik oleh `src/core/gates.py` **sebelum** pemanggilan engine statistik, ML, maupun LLM:

1. ***Hard Acute Safety Bypass* (PNPK SKA — `Kepmenkes HK.01.07/MENKES/876/2026`):**
   - Pemicu: nyeri dada akut/menekan `>15` menit, sesak napas mendadak saat istirahat, keringat dingin, sinkop, atau instabilitas hemodinamik.
   - Tindakan: **hentikan seluruh kalkulator & LLM**; tampilkan instruksi eskalasi IGD instan (EKG 12-sadapan `≤10` menit & evaluasi *hs-cTn* serial).
2. **Eksklusi Pencegahan Sekunder (kode SATUSEHAT WHO ICD-10 2010):**
   - `I20–I25` (PJK/angina/IM), `I50` (gagal jantung), `I60–I69` (stroke/serebrovaskular), `I70–I73` (aterosklerosis/PAD), `Z95.1` (CABG), `Z95.5` (PCI/stent).
   - Tindakan: tolak perhitungan primer; arahkan ke tata laksana pencegahan sekunder (*Very High Risk* otomatis).
3. **Eksklusi Keluhan Kronik Stabil & Populasi Khusus:**
   - Nyeri dada kronik stabil → dialihkan ke jalur **PNPK SKK / ESC 2024 `RF-CL`** *(kandidat Modul B Fase 2)*.
   - Usia `<30` atau `>79` tahun, kehamilan, penyakit jantung bawaan/katup berat → *out-of-scope*, evaluasi klinis individual.
4. **Peringatan Klinis Batas Atas & *Out-of-Distribution (OOD) Gate*:**
   - **Severe Hypertension Banner:** bila `SBP > 180` mmHg atau `DBP > 120` mmHg, tampilkan peringatan krisis/hipertensi berat (memerlukan tatalaksana TD segera sebelum mengandalkan stratifikasi preventif).
   - **OOD Envelope Check:** validasi rentang fisiologis & kuantil distribusi populasi (`NHANES 2017–2023` dan referensi `IFLS-5`) — bila input ekstrem atau berada di luar rentang kalibrasi suatu persamaan (mis. `BMI < 18,5` atau `≥ 40` untuk PREVENT), tampilkan badge ketidakpastian eksplisit alih-alih diam-diam memotong nilai (*silent clipping*).

---

## 3. Layer 1A: *Deterministic Clinical Baseline Engine* (Total CVD 10 Tahun Fatal + Non-Fatal)

### 3.1 Matriks Routing Multi-Baseline (Tanpa Celah Usia 30–79 Tahun)

| Mode Input | Rentang Usia | Status DM | Engine Aktif Utama | Engine Pembanding Regional | Catatan Batas & Transparansi |
|---|---|---|---|---|---|
| **Tier 1 (*Lab-Free*)** | `30–39` | Ya / Tidak | **JAKVAS (2002)** | — | Di bawah batas usia WHO 2019 (`40+`); tampilkan edukasi & *risk enhancers*. |
| **Tier 1 (*Lab-Free*)** | `40–64` | Ya / Tidak | **JAKVAS (2002)** | **WHO 2019 Non-Lab SE Asia** *(tanpa input DM)* | Jika DM = Ya, prioritaskan JAKVAS & sarankan uji lab Tier 2 karena WHO Non-Lab mengasumsikan lab tidak tersedia. |
| **Tier 1 (*Lab-Free*)** | `65–74` | Ya / Tidak | **WHO 2019 Non-Lab SE Asia** | — | Di atas usia derivasi JAKVAS (`25–64`); tandai JAKVAS *out-of-derivation-age*. |
| **Tier 1 (*Lab-Free*)** | `75–79` | Ya / Tidak | *Evaluasi klinis individual* | Rekomendasikan lab **Tier 2** | Di atas batas atas JAKVAS (`64`) & chart WHO (`74`). |
| **Tier 2 (*Lab-Enhanced*)** | `30–39` | Ya / Tidak | **AHA PREVENT (10-th & 30-th)** | — | `base`, `hba1c`, atau `uacr` (tanpa US SDI). |
| **Tier 2 (*Lab-Enhanced*)** | `40–59` | Tidak | **AHA PREVENT (10-th & 30-th)** | **ESC SCORE2-AP (Very High-Risk)** + **WHO 2019 Lab SE Asia** | Tampilkan **rentang estimasi lintas region** (AS vs Indonesia *Very High-Risk*) secara berdampingan. |
| **Tier 2 (*Lab-Enhanced*)** | `40–59` | Ya | **AHA PREVENT (10-th & 30-th)** | **WHO 2019 Lab SE Asia** | SCORE2-AP mengecualikan diabetes; gunakan varian `hba1c`/`uacr` PREVENT bila tersedia. |
| **Tier 2 (*Lab-Enhanced*)** | `60–69` | Tidak | **AHA PREVENT (10-th saja)** | **ESC SCORE2-AP (Very High-Risk)** + **WHO 2019 Lab SE Asia** | Risiko **30-th disembunyikan/dibatasi** (hanya direkomendasikan untuk usia `30–59`). |
| **Tier 2 (*Lab-Enhanced*)** | `60–69` | Ya | **AHA PREVENT (10-th saja)** | **WHO 2019 Lab SE Asia** | SCORE2-AP mengecualikan diabetes. |
| **Tier 2 (*Lab-Enhanced*)** | `70–74` | Ya / Tidak | **AHA PREVENT (10-th saja)** | **WHO 2019 Lab SE Asia** | Di atas batas atas SCORE2-AP (`69`). |
| **Tier 2 (*Lab-Enhanced*)** | `75–79` | Ya / Tidak | **AHA PREVENT (10-th saja)** | — | Di atas batas atas SCORE2-AP (`69`) & WHO 2019 (`74`). |

### 3.2 Spesifikasi Teknis AHA PREVENT (Pure-Python Engine — Erratum Oct 14, 2026)

- **Sumber Resmi:** Khan SS et al., *Circulation* 2024;149(6):430–449 (`PMID: 37947085`, `PMC10910659`) + **Erratum 14/27 Okt 2026** (`PMID: 42872321`, memperbaiki koefisien & pemetaan `hba1c_no_dm` vs `hba1c_dm` pada model `hba1c` & `full`; model `base`, `uacr`, dan `sdi` tidak terdampak).
- **Cakupan Implementasi Internal (`src/baselines/prevent.py`):** **60 set koefisien** (`5 outcome [Total CVD, ASCVD, HF, CHD, Stroke] × 2 sex × 3 varian [base, hba1c, uacr] × 2 horizon [10-th, 30-th]`) dalam Python murni/NumPy (**tanpa dependensi R/Rust di runtime**). Varian `sdi` dan `full` (yang memuat *US ZIP Social Deprivation Index*) **sengaja tidak dipakai untuk Indonesia**.
- **Audit Paket Open-Source:**
  - CRAN `preventr` **v0.12.2** (31 Okt 2026) sudah memuat erratum Okt 2026 → digunakan **sebagai *oracle* uji otomatis** untuk membangkitkan *golden test fixtures* (toleransi paritas **`≤ 1e-4`**).
  - PyPI `pyprevent` v0.1.7 hanya mencakup model `base` (tanpa HbA1c/UACR/CHD/Stroke). **Jangan menyalin koefisien dari port JS/GitHub lama pra-`preventr v0.12.1`**.
- **Rentang Input Valid & Transformasi Internal:**
  - `age`: `30–79` (10-th) / `30–59` (30-th); `sbp`: `90–200` mmHg *(dengan peringatan hipertensi berat bila `> 180`)*; `total_c`: `130–320` mg/dL; `hdl_c`: `20–100` mg/dL; `bmi`: `18,5–39,9` kg/m²; `egfr`: `15–140` mL/min/1,73m²; opsional `hba1c`: `4,5–15,0%` & `uacr`: `0,1–25.000` mg/g.
  - Transformasi logistik:

$$
\hat{p} = \frac{\exp(\text{LP})}{1 + \exp(\text{LP})} \times 100\%
$$

  - Spline *piecewise* di titik `SBP = 110`, `BMI = 30`, `eGFR = 60`, serta interaksi `bp_tx × sbp_gte_110`, `statin × non_hdl_c`, `age × dm`, `age × smoking`, `hba1c_no_dm = (hba1c − 5,3)` (saat `dm=0`), dan `hba1c_dm = (hba1c − 5,3)` (saat `dm=1`).
- **CKD-EPI 2021 *Race-Free eGFR* (`LOINC 98979-8`, Inker et al., *NEJM* 2021, `PMID: 34554658`):**
  - Dengan kreatinin serum $S_{\text{cr}}$ dalam `mg/dL` (`µmol/L ÷ 88,4`), wanita ($\kappa = 0{,}7$, $\alpha = -0{,}241$, $\lambda = 1{,}012$) dan pria ($\kappa = 0{,}9$, $\alpha = -0{,}302$, $\lambda = 1{,}000$):

$$
\text{eGFR} = 142 \times \min\!\left(\frac{S_{\text{cr}}}{\kappa}, 1\right)^{\alpha} \times \max\!\left(\frac{S_{\text{cr}}}{\kappa}, 1\right)^{-1.200} \times 0.9938^{\text{Age}} \times \lambda_{\text{sex}}
$$

### 3.3 ESC SCORE2 Asia-Pacific (2024/2025) & WHO 2019 Southeast Asia

- **ESC SCORE2 Asia-Pacific (`PMID: 39217477`, `PMC11842970`):**
  - **Klasifikasi Indonesia:** **Very High-Risk Region (`≥ 300` kematian CVD / 100.000 jiwa)** — dikonfirmasi pula oleh studi nasional Indonesia **CARMEINA** (*JACC: Asia* Apr 2026, `PMID: 41307520`, `N = 1.064`).
  - *Lab-based only*, usia **`40–69`**, **tanpa CVD dan tanpa diabetes**; 6 input (`sex`, `age`, `smoking`, `SBP`, `TC`, `HDL` / `Non-HDL mmol/L`). Output: risiko 10-th CVD fatal + non-fatal.
- **WHO 2019 CVD Risk Charts — Region GBD *Southeast Asia* (`PMID: 31488387`, `PMC7025029`, PDF resmi `southeast-asia.pdf`):**
  - Usia **`40–74`** (7 pita 5-tahunan); 5 kategori warna: **`<5%`**, **`5%–<10%`**, **`10%–<20%`**, **`20%–<30%`**, **`≥30%`**.
  - **Mode Lab-Based (6 input):** `sex`, `age`, `smoking`, `SBP` (`<120`, `120–139`, `140–159`, `160–179`, `≥180`), `diabetes`, `TC mmol/L` (`<4`, `4–4,9`, `5–5,9`, `6–6,9`, `≥7`).
  - **Mode Non-Lab (5 input):** `sex`, `age`, `smoking`, `SBP`, `BMI` (`<20`, `20–24`, `25–29`, `30–34,9`, `≥35`) — *tanpa variabel DM*.

### 3.4 Jakarta Cardiovascular Risk Score (JAKVAS — Verbatim Kusmana, *Med J Indones* 2002)

Validasi terhadap Framingham (Kusmana 2002, hal. 237): **Sensitivitas `77,9%`**, **Spesifisitas `90,0%`**, PPV `92,2%`, NPV `72,8%`, Kappa `0,652`.

| # | Variabel | Kategori (Kusmana 2002, Tabel 5, hal. 237) | Poin |
|---|---|---|---:|
| **1** | **Jenis Kelamin** | Perempuan / Laki-laki | `0` / `+1` |
| **2** | **Usia (th)** *(MONICA Jakarta 25–64)* | `25–34` / `35–39` / `40–44` / `45–49` / `50–54` / `55–59` / `60–64` | `-4` / `-3` / `-2` / `0` / `+1` / `+2` / `+3` |
| **3** | **Tekanan Darah (JNC-VI)** | Normal (`<130/<85`) / High Normal (`130–139/85–89`) / Gr.1 (`140–159/90–99`) / Gr.2 (`160–179/100–109`) / Gr.3 (`≥180/≥110`) | `0` / `+1` / `+2` / `+3` / `+4` |
| **4** | **IMT (kg/m²)** | `13,79–25,99` (`<26,0`) / `26,00–29,99` / `30,00–35,58` (`≥30,0`) | `0` / `+1` / `+2` |
| **5** | **Merokok** | Tidak pernah / Mantan perokok / Perokok aktif | `0` / `+3` / `+4` |
| **6** | **Diabetes Melitus** | Tidak / Ya | `0` / `+2` |
| **7** | **Aktivitas Fisik Mingguan** | Tidak ada (`sedentary`) / Rendah (`<5` METs) / Sedang (`5–7` METs) / Tinggi (`>7` METs) | `+2` / `+1` / `0` / `-3` |

- **Rentang Skor Eksak:** **`-7` s.d. `+18`**.
- **Jenjang Risiko Terverifikasi (Kusmana 2002 hal. 230 & 237):** **`-7` s.d. `1`** = Rendah (`<10%`) · **`2` s.d. `4`** = Sedang (`10–20%`) · **`≥ 5`** (`5` s.d. `18`) = Tinggi (`>20%`). *(Koreksi penting: hindari salah cetak literatur sekunder seperti `PMC10919708` yang menulis `-7 to -1` dan membuat skor `0–1` tidak terpetakan).*

---

## 4. Layer 1B: *Calibrated Competing-Risk ML Layer* (10-Yr Fatal CVD Mortality — NHANES)

- **Dua Model Terpisah (Nol *Imputation Hack* Lintas Tier — Terverifikasi di `artifacts/`):**
  1. `artifacts/tier1_fatal_cvd.skops` (731 KB, **`ipcw_hgb_monotonic`** + Platt `a = -0,0945, b = 0,9662`) — hanya fitur Tier 1 (`age_years`, `sex`, `sbp_mmhg`, `dbp_mmhg`, `bmi_kg_m2`, `waist_cm`, `smoking_status`, `diabetes_hx`, `bp_meds`, `physical_activity`, `family_hx_early_cvd`).
  2. `artifacts/tier2_fatal_cvd.skops` (856 KB, **`ipcw_hgb_monotonic`** + Platt `a = -0,1005, b = 0,9620`) — fitur Tier 1 + *Full MEC* Tier 2 (`total_chol_mg_dl`, `hdl_chol_mg_dl`, `hba1c_pct`, `egfr_ckdepi2021`, `statin_use`, opsional `uacr_mg_g`).
- **Formulasi *Competing-Risk Survival* (mengatasi `75,28%` kematian non-CVD bersaing di NHANES):**
  - Kandidat algoritma yang dibandingkan secara adil pada horizon **t = 120 bulan**:
    1. `cause_specific_cox_cif` (benchmark statistik survival klasik — tidak di-deploy `skops`)
    2. `ipcw_logistic` (*interpretable linear baseline*, Platt sigmoid)
    3. **`ipcw_hgb_monotonic`** (*non-linear monotonic HistGradientBoosting*, **dipilih untuk Tier 1 & Tier 2**)
  - Seluruh prapemrosesan dibungkus atomik dalam `ColumnTransformer` (`OneHotEncoder`, `SimpleImputer`, `StandardScaler` khusus model linear) **di dalam lipatan *nested CV*** + kalibrasi probabilitas **Platt sigmoid *out-of-fold*** (Isotonic dilaporkan sebagai benchmark).
- **Strategi Validasi Aktual (Bebas *Leakage* & Anti *Lucky-Split*):**
  - *Temporal CV Train:* siklus **`1999–2006`** → ***Temporal 10-Yr Holdout:* siklus `2007–2010` (`N = 6.119`)**.
  - *Evaluasi Tambahan:* cek 5-th pada **`2011–2014`**, *survival C-index* pada **`2007–2018`** & **`2011–2018`**, subgrup *Non-Hispanic Asian* **`2011–2018` (`N = 2.061`, 9 kejadian)**, serta ***final production fit*** pada subkohort uncensored **`1999–2008` (`N = 15.583`, `369` kejadian CVD ≤10 th)**.
- **Ringkasan Hasil Terverifikasi (`artifacts/model_card.json` — `TRIPOD+AI 2024`):**
  - **Tier 1 (`2007–2010`):** AUROC **`0,8177`** (`0,7878–0,8488`), AUPRC `0,0832`, Brier **`0,018872`** (null `0,019514`), ICI **`0,004534`**, O:E `0,7728`, Slope `1,2337`, C-index `2007–2018` `0,7990`, NH-Asian `0,8079`, monotonisitas **PASS** (4/4).
  - **Tier 2 (`2007–2010`):** AUROC **`0,8300`** (`0,8022–0,8584`), AUPRC `0,0840`, Brier **`0,018893`** (null `0,019514`), ICI **`0,004997`**, O:E `0,7739`, Slope `1,1161`, C-index `2007–2018` `0,8113`, NH-Asian **`0,8445`**, monotonisitas **PASS** (6/6).
  - **Head-to-Head vs AHA PREVENT Base (`N = 4.755`, `113` kejadian):** ML Fatal CVD AUROC **`0,8313`** / AUPRC `0,0714` (rerata `2,44%`) vs PREVENT Total CVD AUROC **`0,8350`** / AUPRC `0,0692` (rerata `6,62%`).
  - **Audit Fairness Terdisagregasi & DCA:** tersedia lengkap untuk pria/wanita, strata `30–49` / `50–64` / `65–79`, 5 ras/etnis, dan kurva *Net Benefit* (`1%–10%`).
- **Serialisasi Aman:** Seluruh artefak produksi disimpan dengan **`skops.io`** (nol `pickle`) disertai **`artifacts/model_card.json`** (hash SHA-256 dataset & model, fitur, metrik, dan pengungkapan keterbatasan).

---

## 5. Layer 2: Explainability & Actionable *What-If* Simulator

- **Deterministic Modifiable *What-If* Simulator (Utama — Berbasis Pedoman):** Mengukur penurunan risiko absolut nyata ($\Delta p$) langsung pada persamaan **PREVENT / SCORE2-AP / JAKVAS** untuk intervensi yang memang dapat diubah di layanan primer: berhenti merokok, menurunkan SBP ke `<130` mmHg, perbaikan Non-HDL/HDL, kontrol HbA1c, atau peningkatan aktivitas fisik.
- **ML Attribution (Pendukung — Label Akurat):** Nilai SHAP dihitung dengan **`Explainer` ter-cache** (`@st.cache_resource`), pemetaan nama fitur berbasis `dict` (bukan indeks posisional), dan label sumbu eksplisit **`"Kontribusi terhadap Probabilitas Mortalitas CVD 10-Th"`** (bukan *"Log-Odds"* bila berada di ruang probabilitas).

---

## 6. Layer 3: Guideline-Grounded Clinical Advisory (Hybrid RAG + Gemini + UU PDP)

- **Korpus Pedoman Lokal Terversi (`data/guidelines/`):**
  - *2025 AHA/ACC High Blood Pressure Guideline*, *2026 ACC/AHA Dyslipidemia Guideline*, *2024 ESC CCS & 2025 ESC/EAS Dyslipidaemia Update*, *WHO HEARTS*, *Pedoman PERKI 2024*, serta *PNPK Kemenkes SKK & SKA (`HK.01.07/MENKES/876/2026`)*.
  - Setiap chunk menyimpan metadata `{guideline_id, year, section, rec_class (I/IIa/IIb/III), evidence_level (A/B/C), source_url}`.
- **Alur Generasi & Perbaikan Bug Lama:**
  - *Retrieval* offline-safe di `src/rag/retriever.py` (**`rank_bm25` `BM25Okapi` + pembobotan metadata/tag klinis/`risk_tier`**) menyuplai top-*k* potongan pedoman relevan *(siap diperluas ke dense vector embeddings pada v3.0)*.
  - Panggil **`gemini-3.8-flash`** melalui `httpx` REST dengan header **`x-goog-api-key`** (bukan `?key=` di URL), **memastikan `return` teruji lewat unit test mock HTTP 200** (menutup bug fatal repo lama).
  - Konteks lengkap yang dikirim (seluruh variabel aktif Tier 1/2 **tanpa PII**, skor baseline & rentang regional, *top modifiable drivers*, serta potongan pedoman).
  - Kontrak output wajib tervalidasi **Pydantic `ClinicalAdvisoryOutput`**:
    - `risk_tier`, `summary`, `guideline_recommendations[]` (masing-masing wajib membawa `citation_id`, `rec_class`, `evidence_level`), `follow_up_timeline`, `red_flag_reminders[]`, `contraindication_flags[]`, `abstention_note`, `disclaimer`.
  - **Guardrails & Fallback:** Tolak klaim tanpa sitasi, cek kontraindikasi otomatis (mis. larang olahraga berat bila `SBP > 180`), larang peresepan dosis obat keras spesifik, dan siapkan **fallback deterministik berjenjang** (4 jenjang risiko × Tier 1/2) saat offline/timeout/429/503.
- **Kepatuhan UU PDP No. 27/2022:** Tidak menerima atau meneruskan nama, NIK, nomor RM, atau tanggal lahir ke API LLM lintas batas (Ps. 56); *consent & HCP-only banner*; jejak kesiapan DPIA (Ps. 34).

---

## 7. Layer 4: Kontrak Data HL7 FHIR R4 / SATUSEHAT & Tata Letak Repositori

### 7.1 Pemetaan Terminologi Terverifikasi (`LOINC` / `UCUM` / `SNOMED-CT` / `WHO ICD-10 2010`)

| Variabel | Tier | LOINC / CodeSystem | Satuan UCUM / Nilai |
|---|---|---|---|
| **BP Panel (SBP / DBP)** | T1 | `85354-9` (`8480-6` / `8462-4`) | `mm[Hg]` |
| **Tinggi / Berat / IMT / Lingkar Perut** | T1 | `8302-2` / `29463-7` / `39156-5` / `8280-0` | `cm` / `kg` / `kg/m2` / `cm` |
| **Status Merokok** | T1 | `72166-2` → SNOMED-CT: `449868002` (daily), `428041000124106` (occasional), `77176002` (smoker), `8517006` (ex-smoker), `266919005` (never), `266927001` (unknown) | `valueCodeableConcept` |
| **Aktivitas Fisik (hr/mg)** | T1 | `89555-7` *(durasi: `68516-4`)* | `d/wk` |
| **TC / HDL / LDL / Non-HDL / TG** | T2 | `2093-3` / `2085-9` / `18262-6` (calc `13457-7`) / `43396-1` / `2571-8` | `mg/dL` |
| **GDP / HbA1c / Kreatinin Serum / UACR** | T2 | `1558-6` / `4548-4` / `2160-0` / `9318-7` | `mg/dL` / `%` / `mg/dL` / `mg/g` |
| **eGFR (CKD-EPI 2021 *Race-Free*)** | T2 | **`98979-8`** *(hindari `62238-1` berbasis ras)* | `mL/min/{1.73_m2}` |
| **DM / Hipertensi / Riwayat Keluarga PJK** | Gate/T1 | WHO ICD-10 (2010): `E10, E11, E13, E14` · `I10–I13, I15` · `Z82.4` (SNOMED DM: `73211009`/`44054006`) | 1 kode ICD-10 per `Condition` |
| **Eksklusi Pencegahan Sekunder** | Gate | WHO ICD-10 (2010): `I20–I25`, `I50`, `I60–I69`, `I70–I73`, `Z95.1`, `Z95.5` | `Condition` |

**Aturan Wajib SATUSEHAT FHIR R4:**
- `http://hl7.org/fhir/sid/icd-10` memakai **WHO ICD-10 edisi 2010** (bukan ICD-10-CM AS).
- **1 kode ICD-10 per resource `Condition`**.
- Seluruh `dateTime` wajib **UTC+00 (`+00:00`)** dan **`≥ 2014-06-03`**.
- Referensi menggunakan IHS ID (`Patient/{ihs}`, `Practitioner/{ihs}`, `Encounter/{uuid}`).
- Output dipetakan ke **`RiskAssessment`** (`status`, `method`, `subject`, `encounter`, `basis[]`, `prediction[].outcome` SNOMED `49601007`/`84114007`/`230690007`, `probabilityDecimal`, `qualitativeRisk`, `whenRange` `10 a`/`30 a`, `mitigation`, `note[]`) + log `AuditEvent`/`Provenance` JSONL *append-only*.

### 7.2 Tata Letak Repositori Aktual v2.0

```text
heart-disease-prediction/
├── .github/workflows/ci.yml        # Ruff (src/ tests/ app.py), offline pytest, Docker build & non-root smoke test
├── artifacts/
│   ├── model_card.json             # Metrik TRIPOD+AI, kalibrasi, DCA, fairness & SHA-256
│   ├── tier1_fatal_cvd.skops       # Model produksi Tier 1 (Lab-Free)
│   └── tier2_fatal_cvd.skops       # Model produksi Tier 2 (Lab-Enhanced)
├── assets/                         # Aset visual aplikasi
├── data/
│   ├── guidelines/cardiovascular_guidelines_v2.json  # 20 chunk pedoman terkurasi (AHA/ACC, ESC, WHO, PERKI, PNPK)
│   ├── processed/dataset_card.json # Statistik kohort NHANES & audit DAC-3 (parquet di-gitignore)
│   └── reference/                  # ski_2023_indonesia.json & ood_envelopes.json
├── docs/                           # problem_framing.md, industry_research.md, data_availability_and_ingestion.md,
│                                   # solution_design.md, future_ai_architecture_roadmap.md
├── legacy/                         # Arsip v1 read-only (heart.csv, pkl, kode & notebook lama, README.md)
├── scripts/generate_prevent_golden.R
├── src/
│   ├── api/main.py                 # FastAPI service (5 endpoint REST/FHIR/audit)
│   ├── baselines/                  # prevent.py, prevent_coeffs.py, ckd_epi.py, score2_ap.py, who2019_sea.py, jakvas.py, router.py
│   ├── core/                       # constants.py, schemas.py, gates.py, ood.py
│   ├── data/                       # base_adapter.py, nhanes_adapter.py, nhanes_harmonizer.py, validators.py, reference_loaders.py
│   ├── models/                     # competing_risk.py, calibration.py, evaluate_tripod.py, train_v2.py (MLflow SQLite)
│   ├── rag/retriever.py            # Offline-safe BM25Okapi + metadata guideline retriever
│   ├── services/                   # orchestrator.py, llm_advisor.py, fhir_mapper.py, audit_logger.py
│   └── ui/                         # styles.py, components.py, report.py
├── tests/                          # test_gates.py, test_baselines_golden.py, test_nhanes_pipeline.py,
│                                   # test_ml_quality_and_monotonicity.py, test_llm_advisor.py,
│                                   # test_fhir_mapper.py, test_api.py, test_ui.py (150 tes offline)
├── app.py                          # Entrypoint Streamlit Clinician Cockpit v2.0 (5 halaman)
├── pyproject.toml                  # Konfigurasi Ruff & Pytest
├── requirements.txt                # Dependensi runtime tersemat
├── requirements-dev.txt            # Dependensi dev/train/test (-r requirements.txt)
├── Dockerfile                      # Multi-stage slim non-root container + HEALTHCHECK
└── .dockerignore                   # Eksklusi rahasia, parquet, legacy & dev artifacts
```

---

## 8. Status Eksekusi Tahap 3 (4 Milestone Terukur)

> [!TIP]
> Seluruh 4 milestone telah selesai dikerjakan dan diverifikasi (**Ruff 0 error**, **150/150 tes offline lolos**, serta *smoke test* **Docker multi-stage non-root** lolos pada `/_stcore/health`).

| Milestone | Status | Ruang Lingkup Utama | Verifikasi Selesai (*Definition of Done*) |
|---|---|---|---|
| **3.1 — Core, Gates & Deterministic Baselines** | ✅ Selesai | `src/core/` (Pydantic + eligibility/red-flag/OOD gates) & `src/baselines/` (`CKD-EPI 2021`, `AHA PREVENT` Oct 2026 erratum, `ESC SCORE2-AP Very High-Risk`, `WHO 2019 SEA`, `JAKVAS` Kusmana 2002, router usia/mode). | `test_baselines_golden.py` lulus paritas **60/60** (`max_abs_diff = 0.000493`), tes JAKVAS `-7..1`, tes red-flag SKA & `SBP > 180` lolos (`104 passed`). |
| **3.2 — Data Ingestion & Competing-Risk ML** | ✅ Selesai | `BaseCohortAdapter` & `NHANESAdapter` (1999–2018 + 2019 LMF + harmonisasi + `dataset_card.json`). Latih model `Tier 1` & `Tier 2` `ipcw_hgb_monotonic` + Platt sigmoid → `skops` + `model_card.json`. | `N = 34.269` CleanPP, **DAC-3 PASS** (6/6), **TRIPOD+AI** lengkap (T1 AUROC `0.8177`, T2 AUROC `0.8300`, NH-Asian `0.8445`, monotonisitas **PASS**, head-to-head vs PREVENT). |
| **3.3 — RAG, Fixed LLM Advisor, FHIR & API** | ✅ Selesai | Korpus 20 pedoman + `BM25Okapi` metadata retriever, perbaikan `llm_advisor.py` (`httpx` + `x-goog-api-key`, `return` teruji, Pydantic + fallback 4×2), `fhir_mapper.py`, `audit_logger.py`, dan `FastAPI` (5 endpoint). | Mock HTTP 200, blokir dosis obat & HT berat, validasi UTC `+00:00` & 1-ICD10-per-`Condition`, Zero-PII guardrails lolos (`145 passed`). |
| **3.4 — Clinician Cockpit v2 & Arsip Legacy** | ✅ Selesai | Refactor `app.py` & `src/ui/` (5 halaman, dual Total/Fatal panel, SHAP, What-If, `.txt`/FHIR bersih), arsip v1 ke `legacy/` (tag `v1-legacy-uci`), perbarui `README.md`, `Dockerfile` non-root, `.dockerignore`, & `ci.yml`. | `ruff` 0 error, **150/150 tes offline lolos** (termasuk 4 skenario E2E & `AppTest`), `docker build` & smoke test non-root `uid=999(appuser)` → `/_stcore/health` `ok`. |
