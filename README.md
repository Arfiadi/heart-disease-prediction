# 🫀 Primary Care Cardiovascular Risk Stratification & Preventive Follow-Up CDSS v2.0

[![CI Pipeline](https://github.com/Arfiadi/heart-disease-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Arfiadi/heart-disease-prediction/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B.svg)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168.4-009688.svg)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-F7931E.svg)](https://scikit-learn.org/)
[![skops](https://img.shields.io/badge/Serialization-skops%200.16.0-4C1.svg)](https://skops.readthedocs.io/)
[![FHIR R4](https://img.shields.io/badge/SATUSEHAT-FHIR%20R4-orange.svg)](https://satusehat.kemkes.go.id/)
[![Docker Ready](https://img.shields.io/badge/Docker-Multi--Stage%20Non--Root-2496ED.svg)](https://www.docker.com/)

**Clinical Decision Support System (CDSS v2.0)** khusus tenaga kesehatan (*HCP-facing*) untuk **stratifikasi risiko kardiovaskular pencegahan primer (Framing A)** pada dewasa asimtomatik usia **30–79 tahun** tanpa riwayat CVD sebelumnya. Sistem dirancang dengan arsitektur dual-track **Tier 1 (*Lab-Free* — Puskesmas / CKG)** dan **Tier 2 (*Lab-Enhanced* — Klinik Pratama / MCU)**, pemisahan semantik tegas antara **10-Year Total CVD** dan **10-Year Fatal CVD Mortality**, *hard safety bypass* Sindrom Koroner Akut (SKA), serta kesiapan interoperabilitas **SATUSEHAT FHIR R4** dan kepatuhan **UU PDP No. 27/2022**.

> [!IMPORTANT]
> **Pemberitahuan Deprekasi v1 (`legacy/`):** Versi prototipe v1 berbasis UCI Heart Disease (`heart.csv` / `heart_disease_artifacts.pkl`) telah diarsipkan ke folder [`legacy/`](legacy/README.md) dan *snapshot* Git tag **`v1-legacy-uci`** (`db219aa`). Tidak ada kode atau artefak v1 (termasuk `pickle`) yang digunakan dalam runtime v2.0.

---

## 📌 Problem Framing & Arsitektur Klinis

| Dimensi | Keputusan Desain CDSS v2.0 |
|---|---|
| **Target Pengguna** | Tenaga kesehatan (*HCP-facing*: dokter FKTP, perawat triase, klinik pratama) |
| **Populasi Sasaran** | Dewasa asimtomatik **30–79 tahun** tanpa riwayat CVD terdahulu (*Primary Prevention*) |
| **Mode Input** | **Tier 1 (*Lab-Free*)**: usia, seks, TD, IMT, lingkar perut, rokok, DM, obat HT, aktivitas fisik, riwayat keluarga PJK dini<br>**Tier 2 (*Lab-Enhanced*)**: Tier 1 + TC, HDL-C, kreatinin/eGFR CKD-EPI 2021, HbA1c, UACR, statin |
| **Layer 0 (Safety & OOD Gate)** | *Hard bypass* red-flag SKA (`Kepmenkes HK.01.07/MENKES/876/2026`), deteksi pencegahan sekunder ICD-10 (`I20–I25`, `I60–I69`, dll.), peringatan hipertensi berat (`SBP > 180` / `DBP > 120`), dan deteksi Out-of-Distribution (`p01–p99`) tanpa *silent clipping* |
| **Layer 1A (Deterministik Total CVD)** | **AHA PREVENT (Okt 2026)**, **ESC SCORE2 Asia-Pacific (*Very High-Risk*)**, **WHO 2019 Southeast Asia**, **JAKVAS (Kusmana 2002)**, & **eGFR CKD-EPI 2021 (race-free)** |
| **Layer 1B (ML Fatal CVD)** | Model *competing-risk* **IPCW Histogram Gradient Boosting Monotonik (`skops`)** terkalibrasi Platt sigmoid, dilatih pada **NHANES 1999–2008 + NCHS 2019 LMF** |
| **Layer 2 (What-If Simulator)** | Simulasi penurunan risiko absolut eksak untuk intervensi yang dapat dimodifikasi (berhenti merokok, kontrol TD, lipid, HbA1c) |
| **Layer 3 (Hybrid RAG + Advisory)** | Korpus 20 pedoman terkurasi (AHA/ACC 2025–2026, ESC 2024–2025, WHO HEARTS, PERKI 2024, PNPK SKA 2026) + **Gemini 3.8 Flash** (`x-goog-api-key`, Zero-PII, blokir dosis obat, blokir olahraga pada HT berat) + fallback deterministik 4×2 |
| **Layer 4 (Interoperabilitas & Audit)** | Ekspor/impor **SATUSEHAT FHIR R4** (`RiskAssessment`, WHO ICD-10 2010, UTC `+00:00`, LOINC `98979-8`) dan *append-only* Zero-PII `AuditEvent` JSONL |

Dokumentasi desain lengkap tersedia di [`docs/`](docs/):
- [`problem_framing.md`](docs/problem_framing.md)
- [`industry_research.md`](docs/industry_research.md)
- [`data_availability_and_ingestion.md`](docs/data_availability_and_ingestion.md)
- [`solution_design.md`](docs/solution_design.md)
- [`future_ai_architecture_roadmap.md`](docs/future_ai_architecture_roadmap.md)

---

## ⚖️ Persamaan Klinis Deterministik (Layer 1A — Total CVD 10 Tahun)

Seluruh koefisien diekstraksi dan diverifikasi tanpa pembulatan berlebih:

1. **AHA PREVENT (dengan Erratum HbA1c 14 Okt 2026, `PMID: 42872321`)** — 60 set koefisien dari CRAN `preventr v0.12.2` (3 varian non-SDI: `base`, `hba1c`, `uacr` × 2 horizon × 2 seks × 5 outcome; varian `sdi` dan `full` berbasis US ZIP SDI sengaja dikecualikan untuk Indonesia), lolos uji paritas golden `60/60` (`max_abs_diff = 0.000493`, `0` selisih setelah pembulatan 1 desimal).
2. **ESC SCORE2 Asia-Pacific (*Very High-Risk*)** — Indonesia terpetakan ke strata *Very High-Risk* (`PMC11842970`).
3. **WHO 2019 CVD Risk Charts (*Southeast Asia* / `IDN`)** — mendukung model *lab-based* & *non-lab-based* berbasis kalibrasi GBD 2017.
4. **JAKVAS (Kusmana 2002)** — skor klinis nasional Indonesia (rentang rendah `-7..1` hingga tinggi).
5. **CKD-EPI 2021 (Inker et al.)** — perhitungan eGFR bebas ras dari kreatinin serum.

---

## 📊 Dataset NHANES & Hasil Validasi TRIPOD+AI (Layer 1B)

> [!WARNING]
> **Kejujuran Semantik & Pergeseran Domain (US → Indonesia):** Model ML Layer 1B memprediksi **`10-Year Fatal CVD Mortality Risk (NOT Total CVD)`** — hanya kematian kardiovaskular (`UCOD_LEADING 001` jantung + `005` stroke), sehingga probabilitas absolutnya ~3–4× lebih rendah dibanding estimasi **Total CVD** (fatal + non-fatal) pada AHA PREVENT/SCORE2-AP. Karena kohort berasal dari populasi komunitas AS (1999–2018), penggunaan di Indonesia **wajib dipasangkan** dengan baseline regional **SCORE2-AP (*Very High-Risk*)** dan **WHO 2019 SEA**.

### Ringkasan Kohort (`data/processed/dataset_card.json`)
- **Total NHANES 1999–2018:** `101,316` → Usia 30–79 (`41,267`) → `eligstat == 1` (`41,151`) → MEC non-hamil (`38,927`) → Eksklusi riwayat CVD/tidak diketahui (`4,658`) → **CleanPP `N = 34,269`**.
- **Kejadian 1999–2018 (maks. follow-up `249` bln):** `960` fatal CVD (`774` jantung `001` + `186` stroke `005`; **`562` dalam ≤120 bln**), **`2,924` kematian non-CVD *competing* (`75.28%`)**, total `3,884` kematian.
- **Subkohort Uncensored 1999–2008 (Final Production Fit):** **`N = 15,583`**, **`369` kematian CVD ≤10 th (`2.37%`)**, `1,549` kematian *all-cause*.
- **Subgrup Non-Hispanic Asian (2011–2018, `RIDRETH3 == 6`):** **`N = 2,061`**, `9` kejadian fatal CVD.
- **Kohort Bantu Modern (2017–2023):** **`N = 10,149`** (`2017–2020`: `5,772`, `2021–2023`: `4,377`, Non-Hispanic Asian `1,037`) untuk pembaruan envelope OOD (`p01–p99`).
- **Audit Arah Biologis (DAC-3):** **PASS** untuk seluruh 6 faktor (usia, SBP, merokok aktif, DM, HDL-C, eGFR).

### Evaluasi Holdout Temporal `2007–2010` (`N = 6,119`, `artifacts/model_card.json`)

| Metrik TRIPOD+AI | Tier 1 (*Lab-Free*)<br>`ipcw_hgb_monotonic` | Tier 2 (*Lab-Enhanced*)<br>`ipcw_hgb_monotonic` |
|---|:---:|:---:|
| **Artefak Produksi (`skops`)** | `tier1_fatal_cvd.skops` (731 KB) | `tier2_fatal_cvd.skops` (856 KB) |
| **Parameter Kalibrasi (Platt Sigmoid)** | `a = -0.0945`, `b = 0.9662` | `a = -0.1005`, `b = 0.9620` |
| **AUROC (95% CI)** | **0.8177** (`0.7878–0.8488`) | **0.8300** (`0.8022–0.8584`) |
| **AUPRC (95% CI)** | **0.0832** (`0.0635–0.1169`) | **0.0840** (`0.0662–0.1139`) |
| **Brier Score (vs Null `0.019514`)** | **0.018872** | **0.018893** |
| **ICI (Integrated Calibration Index)** | **0.004534** | **0.004997** |
| **O:E Ratio / Calibration Slope / CITL** | `0.7728` / `1.2337` / `-0.2637` | `0.7739` / `1.1161` / `-0.2623` |
| **Survival C-index (`2007–2018` / `2011–2018`)** | `0.7990` / `0.7787` | `0.8113` / `0.7937` |
| **5-Yr Temporal AUROC (`2011–2014`)** | `0.8006` | `0.8142` |
| **NH-Asian C-index (`2011–2018`, `N=2,061`)** | **0.8079** | **0.8445** |
| **Audit Monotonisitas Klinis** | **PASS** (4/4) | **PASS** (6/6) |

### Perbandingan Kandidat Model (`2007–2010` Temporal Holdout)

| Kandidat Model | Deployable (`skops`) | Tier 1 AUROC / Brier | Tier 2 AUROC / Brier |
|---|:---:|:---:|:---:|
| `cause_specific_cox_cif` | Tidak | `0.8055` / `0.019023` | `0.8057` / `0.018953` |
| `ipcw_logistic` | Ya | `0.8161` / `0.019086` | `0.8191` / `0.019058` |
| **`ipcw_hgb_monotonic`** | **Ya (Dipilih)** | **`0.8177` / `0.018872`** | **`0.8300` / `0.018893`** |

### Head-to-Head vs AHA PREVENT Base (`N = 4,755`, `113` Kejadian Fatal CVD)

| Model | Outcome Semantik | AUROC | AUPRC | Mean Predicted |
|---|---|:---:|:---:|:---:|
| **ML Tier 2 (`ipcw_hgb_monotonic`)** | **10-Yr Fatal CVD Mortality** | **0.8313** | **0.0714** | `2.44%` |
| **AHA PREVENT Base** | **10-Yr Total CVD (Fatal + Non-Fatal)** | **0.8350** | **0.0692** | `6.62%` |

*(Bandingkan kemampuan diskriminasi `AUROC`/`AUPRC`, bukan nilai rerata mentah karena definisi endpoint berbeda).*

---

## 🔒 Kepatuhan Regulasi, Privasi & Keamanan

- **UU PDP No. 27/2022 Pasal 56 (Zero-PII):** Tidak ada NIK, nama, alamat, nomor telepon, atau identitas pasien yang dikirim ke LLM eksternal maupun ditulis ke log audit. `subject_id` di-hash satu arah dengan SHA-256 sebelum dicatat.
- **SATUSEHAT FHIR R4:** Seluruh output `RiskAssessment` menggunakan stempel waktu UTC (`+00:00`, `>= 2014-06-03`), `status="final"`, pemetaan WHO ICD-10 2010 (1 kode per `Condition`), dan kode LOINC standar (`98979-8`).
- **Tanpa `pickle`:** Artefak ML v2.0 diserialisasi eksklusif memakai `skops` dengan *trusted types* eksplisit.
- **Kontainer Produksi Non-Root:** Multi-stage `Dockerfile` (`python:3.11-slim`) hanya memasang `requirements.txt` runtime, mengecualikan dataset mentah/parquet/rahasia via `.dockerignore`, berjalan sebagai `appuser` (non-root), dan menulis log audit ke `/tmp/audit_events.jsonl`.

---

## 📁 Struktur Repositori

```text
heart-disease-prediction/
├── .github/workflows/ci.yml        # Ruff, offline pytest, Docker build & non-root smoke test
├── app.py                          # Streamlit Clinician Cockpit v2.0 (5 halaman)
├── artifacts/
│   ├── model_card.json             # Metrik TRIPOD+AI, kalibrasi, DCA & fairness
│   ├── tier1_fatal_cvd.skops       # Model produksi Tier 1 (Lab-Free)
│   └── tier2_fatal_cvd.skops       # Model produksi Tier 2 (Lab-Enhanced)
├── assets/                         # Aset visual
├── data/
│   ├── guidelines/cardiovascular_guidelines_v2.json  # 20 chunk pedoman terkurasi
│   ├── processed/dataset_card.json # Statistik kohort & audit DAC-3 (parquet di-gitignore)
│   └── reference/                  # ski_2023_indonesia.json & ood_envelopes.json
├── docs/                           # Problem framing, riset industri, ingestion & desain solusi
├── legacy/                         # Arsip v1 read-only (UCI heart.csv, pkl, notebook lama)
├── scripts/generate_prevent_golden.R
├── src/
│   ├── api/main.py                 # FastAPI service (5 endpoint REST/FHIR/audit)
│   ├── baselines/                  # PREVENT Oct 2026, SCORE2-AP, WHO 2019 SEA, JAKVAS, CKD-EPI
│   ├── core/                       # Kontrak Pydantic v2, konstanta, gate Layer 0 & OOD
│   ├── data/                       # Adapter & harmonizer NHANES 1999–2023
│   ├── models/                     # Competing-risk IPCW, Platt, TRIPOD+AI, train_v2 (MLflow)
│   ├── rag/retriever.py            # Hybrid BM25 + metadata guideline retriever
│   ├── services/                   # Orchestrator, LLM advisor, FHIR mapper, AuditLogger
│   └── ui/                         # Styles, Plotly charts, SHAP & clean .txt/FHIR report
├── tests/                          # 150 tes offline di 8 modul uji (gates, golden, NHANES, ML, LLM, FHIR, API, UI)
├── Dockerfile                      # Multi-stage slim non-root container
├── .dockerignore                   # Eksklusi rahasia, parquet, legacy & dev artifacts
├── .env.example                    # Template variabel lingkungan
├── pyproject.toml                  # Konfigurasi Ruff & Pytest
├── requirements.txt                # Dependensi runtime tersemat
└── requirements-dev.txt            # Dependensi dev/train/test (-r requirements.txt)
```

---

## 🚀 Panduan Menjalankan Sistem

### 1. Setup Lokal (`Python 3.11`)
```bash
git clone https://github.com/Arfiadi/heart-disease-prediction.git
cd heart-disease-prediction

python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Runtime saja (Streamlit / FastAPI)
pip install -r requirements.txt

# Atau lengkap dengan pengujian, linting & training ML
pip install -r requirements-dev.txt

# Salin template environment (opsional — tanpa API key otomatis pakai fallback deterministik)
cp .env.example .env
```

### 2. Menjalankan Streamlit Clinician Cockpit v2.0
```bash
streamlit run app.py
```
Buka `http://localhost:8501`.

### 3. Menjalankan FastAPI Inference & FHIR Service
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Endpoint utama:
- `POST /api/v1/assess`
- `POST /api/v1/fhir/risk-assessment`
- `POST /api/v1/audit/decision`
- `GET /api/v1/model-card`
- `GET /health/ready`

### 4. Menjalankan dengan Docker (Non-Root Multi-Stage)
```bash
# Build image produksi
docker build -t heart-disease-cdss:v2 .

# Jalankan Streamlit Cockpit (mode fallback offline tanpa API key)
docker run -d --name cdss-v2 -p 8501:8501 -e CDSS_ALLOW_LIVE_LLM=false heart-disease-cdss:v2

# Atau dengan Gemini Live melalui .env
docker run -d --name cdss-v2 -p 8501:8501 --env-file .env heart-disease-cdss:v2

# Verifikasi kesehatan container
curl http://127.0.0.1:8501/_stcore/health
```

### 5. Deploy ke Streamlit Cloud (Secrets)
1. Buka dashboard [share.streamlit.io](https://share.streamlit.io/) → pilih repositori ini.
2. Masuk ke **Settings → Secrets**, lalu tambahkan:
   ```toml
   GEMINI_API_KEY = "MASUKKAN_GEMINI_API_KEY_ANDA_DI_SINI"
   GEMINI_MODEL = "gemini-3.8-flash"
   CDSS_ALLOW_LIVE_LLM = "true"
   ```
3. Tanpa `GEMINI_API_KEY`, aplikasi otomatis berjalan aman menggunakan fallback deterministik berbasis pedoman AHA/ESC/WHO/PERKI.

### 6. Linting & Pengujian Offline
```bash
ruff check src/ tests/ app.py
PYTHONPATH=. CDSS_ALLOW_LIVE_LLM=false pytest tests/ -m "not network" -v
```
*(Terverifikasi: **Ruff 0 error** dan **150 tes offline lolos** di seluruh 8 modul uji).*

### 7. Re-Training Pipeline (Opsional — Membutuhkan Data NHANES Raw)
```bash
# Training ulang model competing-risk IPCW + logging ke SQLite MLflow (sqlite:///mlruns.db)
python -m src.models.train_v2
```

---

## ⚠️ Disclaimer Medis

Aplikasi ini ditujukan untuk **dukungan keputusan klinis oleh tenaga kesehatan**, riset, dan dokumentasi portofolio rekayasa sistem medis. Sistem ini **bukan** pengganti diagnosis klinis langsung, pemeriksaan fisik/penunjang, maupun kewenangan dokter. Pada gejala red-flag SKA, segera aktifkan protokol kegawatdaruratan sesuai `Kepmenkes HK.01.07/MENKES/876/2026`.

---

## 👤 Author

**Arfi Adi Nugroho**  
*Data Science — Politeknik Elektronika Negeri Surabaya (PENS)*
- **LinkedIn:** [Arfi Adi Nugroho](https://www.linkedin.com/in/arfi-adi-nugroho-58b0a7263)
- **GitHub:** [@Arfiadi](https://github.com/Arfiadi)
- **Email:** arfiadi13@gmail.com
