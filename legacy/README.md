# Legacy v1 Archive (DEPRECATED — Do Not Use for Clinical or Production Decisions)

Folder ini menyimpan artefak dan kode prototipe **v1.0** semata-mata untuk transparansi rekam jejak portofolio dan audit perubahan menuju **CDSS v2.0**. Snapshot utuh v1 sebelum refactor juga tersimpan pada Git tag **`v1-legacy-uci`** (`db219aa`).

## Alasan Penghentian v1.0
1. **Bias Dataset UCI Cleveland 1988 (`heart.csv`):** Hanya 302 baris unik pasien rujukan angiografi invasif (723 duplikasi pada mirror Kaggle 1.025 baris), bukan skrining primer populasi dewasa.
2. **Inversi Label & Pertukaran Kode Fitur:** Varian `heart.csv` Kaggle membalik makna target (`target=1` menjadi normal pada sebagian varian) dan menukar kode `cp`/`thal` terhadap dokumentasi UCI asli.
3. **Kebocoran Fitur Hilir (*Downstream Leakage*):** Fitur `ca`, `thal`, `oldpeak`, `slope`, `exang`, dan `thalach` berasal dari uji stres EKG/angiografi yang tidak tersedia pada kunjungan awal layanan primer (T₀).
4. **Bug Kritis LLM Advisor v1:** `src/services/llm_advisor.py` lama kehilangan pernyataan `return` pada cabang HTTP 200 sehingga selalu jatuh ke fallback, serta menyertakan API key di query URL (`?key=`).
5. **Keamanan Serialisasi:** `heart_disease_artifacts.pkl` menggunakan `pickle` (`sklearn 1.7.2`), digantikan oleh `skops.io` pada v2.0.

## Pengganti v2.0
Gunakan pipeline CDSS v2.0 di root repositori ([README.md](../README.md)):
- **Layer 1A:** Persamaan deterministik (`AHA PREVENT` Oct 2026 erratum, `ESC SCORE2-AP Very High-Risk`, `WHO 2019 Southeast Asia`, `JAKVAS` Kusmana 2002, `CKD-EPI 2021`).
- **Layer 1B:** Model *competing-risk* **10-Year Fatal CVD Mortality Risk** berbasis CDC NHANES `1999–2018` + NCHS `2019` LMF (`N = 34.269`), dievaluasi dengan **TRIPOD+AI** dan disimpan aman sebagai `.skops`.
