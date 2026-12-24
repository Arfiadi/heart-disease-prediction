# 🫀 Future AI Architecture & Engineering Roadmap
## Evolusi CDSS Kardiologi Primer: v1.0 → v2.0 (Terimplementasi) → v3.0 (Target Enterprise & SaMD)

| Metadata | Detail |
|---|---|
| **Status Saat Ini** | **CDSS v2.0 — Terimplementasi & Terverifikasi** (`feat/cdss-v2-primary-prevention` → `main`) |
| **Versi Dokumen** | v2.0 (menggantikan cetak biru v1 berbasis UCI Cleveland 1988) |
| **Tanggal** | 24 Desember 2026 |
| **Dokumen Terkait** | [README.md](../README.md) · [Problem Framing v2.0](./problem_framing.md) · [Solution Design v2.0](./solution_design.md) · [Audit Data & Ingestion v2.0](./data_availability_and_ingestion.md) · [Riset Industri 2024–2026](./industry_research.md) |

> [!NOTE]
> Cetak biru v1.0 sebelumnya (Random Forest `heart.csv` *uncalibrated*, cutoff biner `0.5`, `.pkl`, 14 tes) telah **sepenuhnya digantikan** oleh **CDSS v2.0** dan diarsipkan di [`legacy/`](../legacy/README.md) serta Git tag **`v1-legacy-uci`** (`db219aa`).

---

## 📌 Executive Summary

**CDSS v2.0** (*Primary Care Cardiovascular Risk Stratification & Preventive Follow-Up CDSS*) telah menyelesaikan seluruh fondasi rekayasa **Layer 0–4** yang sebelumnya berada di tahap rencana:
- **Layer 0 (Safety & OOD Gate):** *Hard bypass* red-flag SKA (`Kepmenkes HK.01.07/MENKES/876/2026`), eksklusi pencegahan sekunder ICD-10 (`I20–I25`, `I50`, `I60–I69`, `I70–I73`, `Z95.1`, `Z95.5`), peringatan hipertensi berat (`SBP > 180` / `DBP > 120` mmHg), dan pengecekan *Out-of-Distribution* (`p01–p99`) tanpa *silent clipping*.
- **Layer 1A (Deterministik Total CVD 10 Tahun):** `AHA PREVENT` (Oct 14, 2026 HbA1c Erratum, `PMID: 42872321`, 60 set koefisien non-SDI, uji paritas golden `60/60`), `ESC SCORE2-AP` (*Very High-Risk* Indonesia), `WHO 2019 Southeast Asia` (*lab* & *non-lab*), `JAKVAS` (Kusmana 2002), dan `CKD-EPI 2021` (*race-free eGFR*).
- **Layer 1B (ML *Competing-Risk* 10-Yr Fatal CVD):** Model `ipcw_hgb_monotonic` dengan kalibrasi **Platt sigmoid** pada **CDC NHANES 1999–2018 + NCHS 2019 LMF (`N = 34.269` CleanPP; `15.583` subkohort uncensored `1999–2008`)**, diserialisasi aman dalam format **`skops`** (`artifacts/tier1_fatal_cvd.skops` & `artifacts/tier2_fatal_cvd.skops`) lengkap dengan `artifacts/model_card.json`.
- **Layer 2 (Explainability & *What-If*):** Simulator *What-If* deterministik eksak untuk intervensi yang dapat dimodifikasi + atribusi SHAP ter-cache di ruang probabilitas (`10-Yr Fatal CVD`).
- **Layer 3 (RAG & Clinical Advisory):** Retrieval hibrida offline-safe (`BM25Okapi` + pembobotan metadata/tag klinis/`risk_tier`) atas 20 chunk pedoman terkurasi (AHA/ACC 2025–2026, ESC 2024–2025, WHO HEARTS, PERKI 2024, PNPK SKA 2026), panggilan `gemini-3.8-flash` via REST `httpx` + header `x-goog-api-key` (Zero-PII, validasi Pydantic, blokir dosis obat, blokir olahraga intensitas tinggi pada HT berat), dan *fallback* deterministik 4×2.
- **Layer 4 (Interoperabilitas, API & Operasional):** Layanan **FastAPI** (5 endpoint REST/FHIR/audit), pemetaan **SATUSEHAT HL7 FHIR R4 `RiskAssessment`** (WHO ICD-10 2010, UTC `+00:00`, LOINC `98979-8`), log **Zero-PII `AuditEvent`** JSONL (*append-only*, SHA-256 `subject_id`), Streamlit Clinician Cockpit v2 (5 halaman), **150 tes offline**, `ruff` 0 error, serta `Dockerfile` *multi-stage non-root* terverifikasi.

Dokumen ini memetakan posisi aktual **v2.0** dan agenda evolusi **v3.0** menuju kesiapan *enterprise EHR*, rekalibrasi lokal Indonesia, dan standar *Software as a Medical Device (SaMD)*.

---

## 🎯 Matriks Evolusi (`v1.0` → `v2.0 Terimplementasi` → `v3.0 Target Enterprise`)

| Dimensi | v1.0 (*Legacy UCI — Diarsipkan*) | v2.0 (*Terimplementasi & Terverifikasi*) | v3.0 (*Target Enterprise & SaMD*) |
|---|---|---|---|
| **Problem Framing & Populasi** | Campuran skrining primer + tes invasif UCI 1988 (`N = 302` unik, 70,5% duplikat) | Framing A *HCP-facing* (dewasa asimtomatik 30–79 th), Tier 1 *Lab-Free* & Tier 2 *Lab-Enhanced* | Tambahan modul terpisah **Fase 2: SKK (`ESC 2024 RF-CL` / `CACS-CL`)** |
| **Estimasi Risiko & Kalibrasi** | Random Forest *uncalibrated* (target terbalik pada mirror Kaggle) | **Layer 1A** Total CVD (PREVENT Oct 2026, SCORE2-AP, WHO 2019 SEA, JAKVAS) + **Layer 1B** Fatal CVD `ipcw_hgb_monotonic` + Platt sigmoid (Tier 1 AUROC `0.8177`, ICI `0.004534`; Tier 2 AUROC `0.8300`, ICI `0.004997`) | **Rekalibrasi lokal Indonesia** via `BaseCohortAdapter` + **Inductive Conformal Prediction** (cakupan 95%) |
| **Ambang Keputusan & Utilitas** | Cutoff biner `0.5` | 4 jenjang preventif (`<5%`, `5–7.4%`, `7.5–19.9%`, `≥20%`) + **Decision Curve Analysis (Net Benefit)** + *head-to-head* vs PREVENT (`0.8313` vs `0.8350`) | *Threshold* & *care pathway* dikalibrasi prospektif di puskesmas/klinik percontohan |
| **Gate & Deteksi Anomali (OOD)** | Validasi slider UI sederhana | `src/core/gates.py` (bypass SKA `HK.01.07/MENKES/876/2026`, eksklusi ICD-10, HT berat `>180/120`) + `check_ood_envelope` (`p01–p99`, *NHANES 2017–2023*) | Deteksi drift multivariat real-time & integrasi rentang referensi **IFLS-5 / SKI 2023 microdata** |
| **Explainability (XAI) & What-If** | Bar chart SHAP mentah pada fitur invasif | **What-If Simulator deterministik eksak** (PREVENT/SCORE2-AP/JAKVAS) + SHAP ter-cache di ruang probabilitas (`10-Yr Fatal CVD`) | *Actionable counterfactuals* terintegrasi rencana terapi kolaboratif & tren kunjungan longitudinal |
| **GenAI, RAG & Guardrails** | Prompt Gemini 4 fitur mentah; bug HTTP 200 tidak di-`return`; `?key=` di URL | `BM25Okapi` + metadata retriever (20 chunk), `gemini-3.8-flash` (`x-goog-api-key`), schema Pydantic, cek sitasi, blokir dosis obat & olahraga pada HT berat, *fallback* 4×2 | **Hybrid BM25 + dense vector embeddings**, verifikasi **NLI faithfulness**, & tracing **Langfuse / OpenInference** |
| **Arsitektur & Serialisasi** | Monolit Streamlit + `heart_disease_artifacts.pkl` (`pickle`) | Core terpisah (`src/services/orchestrator.py`), **FastAPI** (5 endpoint) + Streamlit Cockpit v2, **`skops`**, `Dockerfile` *multi-stage non-root* | Ekspor **ONNX Runtime** / microservices terukur + autoscaling & observabilitas OpenTelemetry |
| **Interoperabilitas & Audit** | Form manual saja, tanpa audit trail | Mapper **SATUSEHAT FHIR R4 `RiskAssessment`** (WHO ICD-10 2010, UTC `+00:00`, LOINC `98979-8`) + Zero-PII `AuditEvent` JSONL (SHA-256 `subject_id`) | Integrasi live **OAuth2 SATUSEHAT**, **SMART on FHIR App Launch v2.2.0**, **CDS Hooks STU 2.0**, & audit store terenkripsi |
| **Fairness & Monotonisitas** | Belum diaudit | Laporan terdisagregasi pria/wanita, 3 strata usia, 5 ras/etnis + NH-Asian (`N = 2.061`, C-index `0.8445` Tier 2) + uji monotonisitas CI **PASS** (4/4 T1, 6/6 T2) | Audit keadilan berkala pada populasi Indonesia multi-region & uji bias prospektif (`DECIDE-AI`) |
| **Observabilitas & Drift** | Log konsol lokal | `model_card.json` + `dataset_card.json` terversi, hash SHA-256 artefak, & CI GitHub Actions (`ruff`, `150` tes offline, Docker smoke test) | **Evidently AI** (*data & concept drift* otomatis) + mekanisme *alerting* & re-kalibrasi terjadwal |

---

## 🏗️ Arsitektur Target Enterprise v3.0

```mermaid
flowchart TD
    subgraph EHR["EHR & SATUSEHAT Ekosistem"]
        A["RME FKTP / SATUSEHAT (HL7 FHIR R4)"]
        B["SMART on FHIR v2.2 / CDS Hooks STU 2.0"]
    end

    subgraph CORE["CDSS Core Engine (FastAPI + ONNX / skops)"]
        C["Layer 0: Gate SKA Akut, ICD-10 & OOD Multivariat"]
        D["Layer 1A: Persamaan Total CVD + Kalibrasi Indonesia"]
        E["Layer 1B: Model Competing-Risk + Conformal 95%"]
        F["Layer 1C (Fase 2): Modul SKK ESC 2024 RF-CL / CACS-CL"]
        G["Layer 2: Exact What-If & Probability-Space SHAP"]
    end

    subgraph GENAI["Guideline Hybrid RAG & Guardrails"]
        H["Korpus Pedoman (BM25 + Dense Vector Store)"]
        I["Gemini / In-Region LLM (Zero-PII Gateway)"]
        J["Pydantic Schema, Citation & NLI Faithfulness Check"]
    end

    subgraph GOV["Governance, Observability & HITL"]
        K["Clinician Cockpit (HITL Override & Rationale)"]
        L["Encrypted Audit Store (FHIR AuditEvent & Provenance)"]
        M["Evidently Drift Monitor & Langfuse LLMOps"]
    end

    A --> B --> C
    C --> D
    C --> E
    C --> F
    D --> G
    E --> G
    G --> I
    H --> I
    I --> J
    J --> K
    K --> L
    L --> M
    D --> M
    E --> M
```

---

## 🔭 Enam Workstream Target v3.0

### 1. Rekalibrasi Kohort Longitudinal Indonesia (`BaseCohortAdapter`)
- Memanfaatkan antarmuka `src/data/base_adapter.py` untuk mengintegrasikan dataset *restricted* berizin resmi: **MESA / ARIC / UK Biobank** (*adjudicated fatal + non-fatal Total CVD*), **SKI 2023 microdata** (Kemenkes RI), **RAND IFLS-5** (distribusi kovariat Indonesia asli untuk OOD), dan kohort pilot prospektif FKTP/SATUSEHAT.
- Melakukan *recalibration* intersep dan slope (*update-in-time & region*) terhadap populasi Indonesia guna mengatasi *domain shift* AS → Indonesia.

### 2. Integrasi EHR & SATUSEHAT Live
- Menambahkan alur autentikasi **OAuth2 SATUSEHAT**, peluncuran **SMART on FHIR App Launch v2.2.0** dari dalam RME Puskesmas/Klinik, serta webhook **CDS Hooks STU 2.0** (`patient-view` dan `order-sign` dengan pencatatan *override reason*).

### 3. Modul Fase 2 — Sindrom Koroner Kronik (SKK)
- Membangun jalur terpisah (di luar Framing A asimtomatik) bagi pasien **nyeri dada kronik stabil** mengacu pada **ESC 2024 CCS `RF-CL` & `CACS-CL`** serta **PNPK Kemenkes SKK** (PERKI 2024).

### 4. Kuantifikasi Ketidakpastian & Serving Lanjutan
- Menambahkan **Inductive Conformal Prediction** (interval prediksi/cakupan 95%) untuk menandai kasus ambang batas ambigu agar diprioritaskan pada tinjauan klinisi.
- Menyediakan ekspor **ONNX Runtime** sebagai opsi serving latensi rendah lintas bahasa di samping `skops`.

### 5. Dense Semantic RAG & Observabilitas Produksi
- Memperluas `src/rag/retriever.py` dari `BM25Okapi` + pembobotan metadata menjadi **hybrid BM25 + dense vector embeddings** dengan verifikasi *faithfulness* berbasis NLI.
- Mengintegrasikan **Langfuse / OpenInference** (latensi, token, versi prompt, evaluasi sitasi), **Evidently AI** (KS-test / Chi-square *data & concept drift*), serta penyimpanan audit terenkripsi dengan retensi sesuai regulasi.

### 6. Kepatuhan Regulasi Indonesia & Evaluasi Prospektif
- Menyiapkan berkas lengkap **DPIA (UU PDP No. 27/2022 Ps. 34)**, tata kelola transfer lintas batas (**Ps. 56** / opsi *in-region LLM*), dan evaluasi klinis prospektif mengacu pada **DECIDE-AI**.
- Bila beranjak dari prototipe riset menuju penggunaan klinis luas, mengikuti jalur resmi **Kemenkes Regulatory Sandbox** (`KMK No. HK.01.07/MENKES/1280/2023`) dan izin edar **Alat Kesehatan / SaMD** di **Kemenkes RI — Ditjen Farmalkes** (*bukan BPOM*).

---

## 🗺️ Peta Jalan Bertahap (`v2.1` → `v3.0`)

| Fase | Fokus Utama | Keluaran Terukur |
|---|---|---|
| **v2.1 — Local Reference & Dense RAG** | Tambah referensi kovariat IFLS-5 (setelah registrasi manual), perluas `retriever.py` dengan *dense embeddings*, tambah metrik *bootstrap* CI fairness | Laporan *covariate shift* AS vs ID + evaluasi *recall@k* RAG |
| **v2.2 — Uncertainty & Observability** | Tambah *Conformal Prediction* 95%, ekspor ONNX opsional, integrasi **Evidently AI** & **Langfuse** (opt-in) | Dashboard drift + tracing LLMOps tanpa PII |
| **v2.3 — EHR Interoperability** | Adapter **OAuth2 SATUSEHAT**, **SMART on FHIR v2.2.0**, & endpoint **CDS Hooks STU 2.0** | Uji *end-to-end* di sandbox SATUSEHAT |
| **v2.4 — Modul SKK (Fase 2)** | Implementasi kalkulator **ESC 2024 `RF-CL` & `CACS-CL`** / PNPK SKK untuk pasien nyeri dada kronik stabil | Rute `oos_chronic_chest_pain` terhubung penuh |
| **v3.0 — Local Calibration & Regulatory Readiness** | *Plug-in* kohort longitudinal berizin + rekalibrasi Indonesia, DPIA final, uji prospektif **DECIDE-AI**, & pendaftaran **Kemenkes Regulatory Sandbox** | Kesiapan pilot FKTP & pengajuan jalur Ditjen Farmalkes |
