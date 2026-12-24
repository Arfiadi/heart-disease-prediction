# Riset Solusi Industri, Standar Klinis & Tata Kelola CDSS Kardiologi (2024–2026)

| Metadata | Detail |
|---|---|
| **Tujuan Dokumen** | Memetakan lanskap standar klinis, solusi komersial/industri tervalidasi, standar evaluasi ML, arsitektur produksi CDSS/LLM, serta kerangka regulasi global dan Indonesia (2024–2026) untuk masalah yang sama dengan `Arfiadi/heart-disease-prediction`. |
| **Dokumen Pendamping** | [Problem Framing Final v2.0](./problem_framing.md) (spesifikasi ruang lingkup & *Data Acceptance Criteria* yang diturunkan dari riset ini) |
| **Tanggal** | 23 Desember 2026 |
| **Basis Verifikasi** | Literatur *peer-reviewed* (PubMed, *The Lancet*, *Nature Medicine*, *BMJ*, *JACC*, *Eur Heart J*, 2024–2026), basis data izin FDA 510(k)/De Novo (openFDA hingga akhir 2026), serta data & regulasi nasional Indonesia (Kemenkes RI, BPJS Kesehatan, SKI 2023, UU PDP No. 27/2022). |

---

## 1. Taksonomi Tiga Gerbang Keputusan Klinis (2024–2026)

Dalam praktik kardiologi modern, **tidak ada** sistem klinis tervalidasi yang mencampur pencegahan primer, uji latih stres, dan pencitraan invasif ke dalam satu classifier tabular. Industri memisahkan keputusan secara ketat berdasarkan **presentasi pasien** dan **tindakan klinis**:

| Dimensi | Gerbang A: Pencegahan Primer (Risiko CVD 10/30-Th) | Gerbang B: *Pre-Test Probability* PJK Stabil | Gerbang C: Triase Sindrom Koroner Akut (IGD) |
|---|---|---|---|
| **Target Pasien** | Dewasa **asimtomatik** tanpa riwayat CVD | Pasien rawat jalan **simtomatik** (nyeri dada stabil / sesak) | Pasien nyeri dada **akut** dicurigai SKA di IGD / EMS |
| **Keputusan Klinis** | Memulai/intensifikasi statin, antihipertensi, aspirin, terapi CKM & gaya hidup | Tunda tes vs order CACS vs CCTA vs pencitraan stres vs kateterisasi invasif langsung | *Rule-out* & pulangkan aman vs observasi vs aktivasi *cath lab* emergensi |
| **Standar Model (2024–2026)** | **AHA PREVENT** (2024; diadopsi pedoman HBP 2025 & Dislipidemia 2026), **ESC SCORE2 / SCORE2-OP / SCORE2-Diabetes / Asia-Pacific**, **QR4/QRISK4** (2024), **JAKVAS** (Indonesia) | **ESC 2024 CCS `RF-CL` & `CACS-CL`**, **AHA/ACC 2021 Chest Pain PTP** (Juarez-Orozco 2019), **PNPK Kemenkes RI SKK** (PERKI 2024) | Jalur **hs-cTn 0/1h & 0/2h**, **High-Sensitivity HEART Pathway**, **TIMI**, **GRACE 2.0**, **PNPK SKA** (`Kepmenkes HK.01.07/MENKES/876/2026`) |
| **Input Inti** | Usia, gender, SBP, Total/HDL-C, merokok, DM, obat TD/statin, **eGFR**, IMT (+ opsional UACR, HbA1c, SDI; komorbiditas EHR pada QR4) | Usia, gender, skor gejala nyeri dada/sesak, jumlah 5 faktor risiko (riwayat keluarga, merokok, dislipidemia, HTN, DM) ± CACS | Riwayat akut, EKG 12-sadapan akut, usia, faktor risiko, **troponin sensitivitas tinggi (hs-cTn) serial**, hemodinamik/Killip, kreatinin |
| **Irisan dengan Fitur UCI Cleveland** | Lemah (`age`, `sex`, `trestbps`, `chol` saja; tanpa HDL, merokok, eGFR, obat) | **Paling dekat** pada Tahap 1–2 (`age`, `sex`, `cp` + metrik ExECG `oldpeak`, `slope`, `exang`, `thalach`), namun *tanpa* `ca`/`thal` | **Tidak kompatibel** (tanpa hs-cTn serial, kriteria EKG iskemik akut, dan hemodinamik; dilarang untuk triase akut) |

### 1.1 Tonggak Pedoman Utama (2024–2026)

1. **AHA PREVENT Equations** (Khan et al., *Circulation* Feb 2024, PMID `37947085`): Diturunkan dari `N = 3.281.919` dan divalidasi eksternal pada `N = 3.330.085` dewasa AS (usia 30–79; total **6.6 juta pasien**). Spesifik gender, **bebas-ras**, memperhitungkan risiko bersaing (*competing risk*), dan mengintegrasikan kerangka **Cardiovascular-Kidney-Metabolic (eGFR, opsional UACR, HbA1c, SDI)**. C-statistic eksternal: **0.794** (wanita) dan **0.757** (pria).
   - Resmi menggantikan 2013 *Pooled Cohort Equations* (PCE) pada **2025 AHA/ACC High Blood Pressure Guideline** (PMID `40811497`; ambang terapi hipertensi tahap 1 `≥7.5%`) dan **2026 ACC/AHA Dyslipidemia Guideline** (Mei 2026, PMID `41824590`; ditambah skrining Lp(a) sekali seumur hidup dan ApoB selektif).
   - Terintegrasi langsung ke platform EHR nasional **Epic** per September 2026.
2. **ESC SCORE2 / SCORE2-OP / Asia-Pacific & QR4:**
   - *2025 Focused Update ESC/EAS Dyslipidaemias Guidelines* (Nov 2025, PMID `40878289`) beralih penuh dari SCORE (fatal-only) ke **SCORE2/SCORE2-OP** (fatal + non-fatal 10 tahun hingga usia 89). Tersedia pula model **SCORE2 Asia-Pacific**.
   - **QR4 / QRISK4** (Hippisley-Cox et al., *Nature Medicine* Mei 2024, PMID `38637635`): Derivasi `9.98 juta` & validasi `6.79 juta` rekam EHR UK NHS (total **16.8 juta**), menambah 9 faktor risiko baru (kanker otak/paru/darah/mulut, PPOK, Down syndrome, pre-eklampsia, depresi pascapersalinan). C-statistic eksternal: **0.835 (wanita)** dan **0.814 (pria)**.
3. **2024 ESC Guidelines for Chronic Coronary Syndromes (CCS)** (Vrints et al., *Eur Heart J* Sept 2024, PMID `39210710`): Menggantikan tabel PTP 2019 (serta model lawas *Diamond-Forrester 1979* / *CAD Consortium 2012* yang melebih-lebihkan risiko 2–3×) dengan **RF-CL** dan **CACS-CL** (tervalidasi >80.000 pasien):
   - **Sangat Rendah (`≤5%`):** Tunda pemeriksaan diagnostik (~38% rujukan kontemporer direklasifikasi aman ke sini).
   - **Rendah (`>5% – ≤15%`):** Pertimbangkan CACS (`CACS-CL`); tunda bila `CACS = 0` atau uji selektif.
   - **Menengah (`>15% – ≤50%`):** **CCTA** sebagai lini utama (Class I).
   - **Tinggi (`>50% – ≤85%`):** Pencitraan stres fungsional atau CCTA.
   - **Sangat Tinggi (`>85%`):** Angiografi koroner invasif (ICA) langsung.
4. **Standar Klinis Indonesia (Kemenkes RI & PERKI):**
   - **Jakarta Cardiovascular Risk Score (JAKVAS):** Modifikasi Framingham untuk Faskes Primer Indonesia (7 variabel non-invasif: gender, usia, TD, merokok, DM, IMT, aktivitas fisik mingguan); validasi menunjukkan **Sensitivitas `77.9%`**, **Spesifisitas `90.0%`**, PPV `92.2%`, NPV `72.8%` (PMC `10919708`).
   - **PNPK Tata Laksana Sindrom Koroner Kronik (SKK):** Mengacu pada ESC 2024, ACC/AHA 2023, dan PERKI 2024 (mencantumkan logika ambang PTP `<15%` dan `>85%` serta Duke Treadmill Score).
   - **PNPK Tata Laksana Sindrom Koroner Akut (SKA):** **Kepmenkes No. HK.01.07/MENKES/876/2026**.

### 1.2 Konteks Sistem Kesehatan Indonesia (2024–2026)

Data nasional menegaskan bahwa *bottleneck* terbesar penyakit jantung di Indonesia berada pada **stratifikasi risiko dan tindak lanjut di layanan primer (FKTP)**, bukan semata di ruang kateterisasi:
- **BPJS Kesehatan (Beban Katastropik):** Total pembiayaan 7 penyakit katastropik mencapai **Rp 50,3 triliun** untuk **59,9 juta kasus** pada tahun 2025 (**26,42%** dari total biaya layanan kesehatan BPJS). Penyakit jantung menempati peringkat #1 — sepanjang tahun 2024 saja menyerap **Rp 14,6 triliun** untuk **25,8 juta kasus**.
- **Survei Kesehatan Indonesia (SKI 2023):** Prevalensi **hipertensi nasional mencapai 30,8%**, menegaskan tingginya populasi berisiko kardiometabolik di hulu.
- **Program Cek Kesehatan Gratis (CKG) Kemenkes RI:** Berjalan di **>10.000 Puskesmas** dan melayani **109,3 juta jiwa** sepanjang 2026 (per Oktober 2026), menghasilkan lonjakan data skrining primer yang membutuhkan dukungan stratifikasi risiko dan rujukan terstandar bagi dokter umum.

---

## 2. Lanskap Solusi Komersial & Klinis Industri (2024–2026)

Per Maret 2026, terdapat **lebih dari 200 algoritma AI kardiologi berizin FDA**. Berikut pemetaan benchmark utama di empat kategori.

### 2.1 Pencitraan Koroner Non-Invasif & Multimodal AI (Pengganti Fluoroskopi/Thallium)

| Solusi | Input | Keputusan Klinis | Izin Regulasi & Bukti Uji Klinis (2024–2026) | Integrasi Alur Kerja |
|---|---|---|---|---|
| **HeartFlow** (`FFRct`, `RoadMap`, `Plaque`) | DICOM CCTA standar (tanpa pindaian/radiasi ekstra) | Signifikansi fungsional stenosis (`FFRct ≤0.80`) guna mencegah kateterisasi tak perlu; beban plak | **FDA De Novo `DEN130045`**, 510(k) **`K213857`**, **`K250902`** (Jul 2025); CE Mark. **PRECISE RCT** (PMID `37610731`): −70% kateterisasi invasif tak perlu. **FISH&CHIPS** (*Nature Medicine* Jun 2025, PMID `40186078`, 27 RS NHS UK, **90.553 CCTA**): penurunan angiografi invasif (`aHR 0.93`, P<0.001). | Push DICOM otomatis dari CT/PACS → cloud CFD+AI → model 3D & laporan terstruktur kembali ke PACS/EHR; didukung kode CPT. |
| **Cleerly** (`LABS`, `Plaque`, `ISCHEMIA`) | DICOM CCTA standar | Fenotiping plak kuantitatif seluruh arteri + prediksi iskemia berbasis CCTA | **FDA 510(k):** LABS (`K202280`, **`K242338`** Mar 2025, **`K260588`** Jul 2026); Plaque (**`K261210`** Jul 2026); ISCHEMIA (`K231335`, **`K262839`** Okt 2026). **CONFIRM2** (*JACC Adv* Mar 2026, PMID `41906604`, `N = 3.551`): AUC MACE melompat dari **ESC RF-CL `0.63` → `0.76`**. Cakupan asuransi Cigna & Aetna (2025–2026). | Pemrosesan cloud dari PACS → laporan terstruktur CAD-RADS/plak + ringkasan visual pasien. |
| **Caristo Diagnostics** (`CaRi-Heart`, `CaRi-Plaque`) | DICOM CCTA rutin + faktor risiko klinis | Mengukur **inflamasi koroner** (*Fat Attenuation Index* / `FAI-Score`) + plak menjadi skor `AI-Risk` | CE/UKCA; **510(k) `K242240`** (Feb 2025); **FDA De Novo `DEN250042` (28 Jul 2026)**. **ORFAN** (*The Lancet* Jun 2024, PMID `38823406`, **`N = 40.091`**): FAI kuartil atas memprediksi mortalitas jantung **HR 29.8** independen dari stenosis; 81.1% tanpa stenosis obstruktif menyumbang 66.3% MACE. | Add-on cloud pada alur CCTA rutin → kembali ke workstation kardiolog/radiolog. |
| **Elucid** (`PlaqueIQ`, `FFR-IQ`) | DICOM CTA koroner/vaskular | Karakterisasi jaringan plak tervalidasi histologi (inti nekrotik kaya lipid, perdarahan intraplak) & CT-FFR | **510(k):** `K221463`, **`K241524`** (Sep 2024), **`K261855`** (Sep 2026), **`FFR-IQ K262015`** (Sep 2026); CE Mark. | Upload DICOM/PACS → laporan plak kuantitatif & FFR-IQ ke workstation pembaca. |
| **Ultromics** (`EchoGo Core`, `Pro`, `HF`, `Amyloidosis`) | Klip DICOM ekokardiografi TTE & stres | EF/GLS otomatis, rujukan CAD stres-eko, deteksi **HFpEF** & **amiloidosis jantung** | **510(k):** **`K240013`** (HF v2.0 Sep 2024), **`K240860`** (Amyloidosis Nov 2024). **PROTEUS RCT** (*NEJM AI* Nov 2024, PMID `42932762`, `N = 2.341`): AUROC 0.63 vs 0.55 — **gagal memenuhi margin non-inferioritas** keseluruhan (sinyal manfaat hanya di pusat volume rendah). | Routing DICOM *zero-click* → laporan injeksi langsung ke sistem pelaporan eko. |
| **AI CAC Oportunistik & Suite Alternatif** (`BunkerHill`, `Nanox.AI`, `Artrya`, `Circle`, `Keya`) | CT toraks non-gated rutin atau CCTA | Deteksi insidental kalsium koroner (CAC) untuk memicu terapi lipid preventif | **510(k):** BunkerHill (`K240369`, **`K260166`** Mar 2026); Nanox.AI `HealthCCSng` (**`K241440`** Agt 2024); Artrya `Salix` (**`K251837`** Agt 2025); Circle `cvi42 Plaque` (**`K251027`** Okt 2025); Keya `DEEPVESSEL` (**`K260497`** Jun 2026). | Pemrosesan latar PACS pasif → peringatan pada laporan radiologi & *care-gap worklist* EHR. |

### 2.2 AI Sinyal EKG, Stetoskop Digital, Point-of-Care & Wearable

| Solusi | Input | Keputusan Klinis | Izin Regulasi & Bukti Uji Klinis (2024–2026) | Integrasi Alur Kerja |
|---|---|---|---|---|
| **CorVista System** *(pembanding non-imaging terdekat)* | Sinyal istirahat **PPG + OVG** (215 detik, tanpa radiasi/treadmill) | *Rule-out* PJK fungsional di klinik rawat jalan (+ add-on PH & PCWP) | **510(k):** **`K232686`** (CAD), **`K233666`** (PH Apr 2024), **`K253576`** (PCWP Jul 2026). **IDENTIFY** (Mei 2024, `N = 1.816`, PMID `38786284`): **AUC 0.80**, Sens 85%, Spec 58%, **NPV 99%** pada prevalensi 4%. | Kereta akuisisi klinik (7 sadapan + PPG jari) → inferensi cloud → laporan instan dokter. |
| **Eko Health** (`SENSORA`, CORE 500/300) | EKG 1–3 sadapan + fonokardiogram 15 detik saat auskultasi | Skrining lini primer: LVEF rendah (`≤40%`), murmur struktural, AFib | **510(k):** `ELEFT` (**`K233409`** Mar 2024), **`EFAST` transformer (`K251494`** Agt 2025), CORE 300 (**`K261694`** Jul 2026). Pembayaran nasional **CMS OPPS** (Des 2025). **TRICORDER Cluster-RCT** (*The Lancet* Feb 2026, PMID `41619752`, **1.55 juta pasien**): **netral pada ITT** (`IRR 0.94`, CI `0.86–1.02`) akibat friksi adopsi dokter, meski deteksi naik saat alat dipakai. | Stetoskop Bluetooth → aplikasi mobile/EHR memberi peringatan biner saat pemeriksaan fisik. |
| **Anumana / Mayo Clinic AI-ECG** | Gelombang EKG 12-sadapan standar (10 detik) | Skrining oportunistik **Low EF**, **PH**, dan **Amiloidosis Jantung** | **510(k):** **`K250652`** (LEF Jul 2025), **`K252360`** (PH Mar 2026), **`K253801`** (Amiloidosis Apr 2026). Berakar pada **EAGLE cluster-RCT** (*Nature Medicine* 2021, `N = 22.641`, +32% diagnosis EF rendah). | Pasif di sistem EKG RS (mis. GE MUSE) & InBasket EHR. |
| **Tempus AI-ECG** | Gelombang EKG 12-sadapan standar | Prediksi insiden **AFib 12 bulan**, Low EF, PH, MR | **510(k):** `ECG-AF` (**`K233549`** Jun 2024), `Low EF` (**`K250119`** Jul 2025), `PH` (**`K253699`** Agt 2026), `MR` (**`K254297`** Sep 2026). | Terintegrasi repositori EKG/EHR untuk registri *care-gap*. |
| **Viz.ai** (`Viz Cardio Suite`) | EKG 12-sadapan & CT toraks/aorta | Triase & koordinasi tim **HCM**, **PE (RV/LV)**, patologi aorta *(bukan skor PJK tabular)* | **De Novo `DEN230003`** (Viz HCM); **510(k) `K221100`** (RV/LV), **`K223443`** (AAA). | Aplikasi mobile/web tim multidisiplin dengan alert & chat terenkripsi. |
| **Powerful Medical** (`PMcardio` *Queen of Hearts*) | Foto / XML EKG 12-sadapan | Deteksi akut **OMI** di luar kriteria STEMI kaku untuk aktivasi *cath lab* | **FDA De Novo `DEN250044` (3 Sep 2026)**; CE MDR Class IIb. Studi retrospektif (*Eur Heart J Digit Health* Mar 2026, PMID `41624558`, `N = 304`): Sens **89.2% vs 68.3%**, Spec **72.9% vs 51.7%**. | Foto EKG dari smartphone IGD/EMS atau integrasi XML RS. |
| **AliveCor** (`KardiaMobile 6L` & `Kardia 12L`) | EKG personal 1–6 sadapan; EKG klinik 12-sadapan | Deteksi AFib/aritmia & skrining 12-sadapan klinik cepat | **510(k):** Kardia 12L (`K231010`/`K232035`, update **`K262940`** Nov 2026), Kardia 1L (**`K262139`** Nov 2026). | Aplikasi pasien + portal klinisi **KardiaPro** / ekspor EHR PDF. |
| **Wearables Konsumen** (`Apple`, `Samsung`, `Google/Fitbit`) | PPG pergelangan, EKG 1-sadapan, akselerometer | Notifikasi skrining AFib, *Sleep Apnea*, tren **Hipertensi**, **Loss of Pulse** | **Apple:** Sleep Apnea (**`K240929`**), **Hypertension Notification (`K250507`, Sep 2025)**. **Samsung:** Sleep Apnea (`DEN230041`, `K261011`). **Google/Fitbit:** **Loss of Pulse (`K242967`, Feb 2025)**. | Alert OTC konsumen yang merujuk ke evaluasi klinis formal (bukan diagnosis). |

### 2.3 EHR-Native CDS, Ambient AI, Clinical LLM & RPM

| Kategori / Solusi | Input & Fungsi Utama | Status Regulasi & Validasi | Integrasi Alur Kerja |
|---|---|---|---|
| **Epic Cognitive Computing / Nebula** | Data EHR terstruktur real-time untuk triase perburukan (*Deterioration Index*), sepsis, dan modul CVD native (**PREVENT, ASCVD, HEART, CHA2DS2-VASc**) | **Non-Device CDS**; tunduk pada transparansi **ONC HTI-1 DSI** (mulai 2025). Validasi independen menegaskan perlunya kalibrasi ulang lokal. | Native di Epic Hyperspace Storyboard, SmartForms & BestPractice Advisories (tanpa input manual ulang). |
| **Oracle Health (Cerner)** | Data EHR + suara klinisi (*Clinical AI Agent*) untuk *guideline reminders*, ASCVD/HEART (`Discern Expert`), dokumentasi | **Non-Device CDS** & otomasi administratif. | Native EHR + webhook **CDS Hooks** saat *order entry*. |
| **Ambient AI** (`Abridge`, `Nabla`, Microsoft `DAX Copilot`) | Audio konsultasi + konteks rekam medis untuk menyusun draf catatan SOAP/kardiologi *(bukan diagnosis PJK)* | Software administratif non-device; evaluasi (*JAMIA* Nov 2026, PMID `43077293`) menyorot beban dokumentasi & kontrol halusinasi. | Tersemat langsung di Epic Haiku/Hyperspace & Oracle Health. |
| **Clinical LLM CDSS** (`OpenEvidence`, `Glass Health`, Google `MedGemma 1.5 / AMIE`) | Kueri klinis bebas / vignet kasus → sintesis literatur bersitasi (**OpenEvidence** bermitra NEJM/JAMA; >757.000 dokter AS, >40% dokter praktik, >20 jt kueri/bln, valuasi USD 12 miliar awal 2026), rencana diferensial (**Glass Health**), riset penalaran diagnostik (**AMIE**, *Nature* 2025) | Referensi klinis / riset (*non-device*, bukan SaMD diagnostik mandiri FDA). | Web/mobile & *side-panel* klinisi; setiap klaim disertai sitasi sumber *peer-reviewed*. |
| **Cohere Health** *(berbeda dari vendor LLM Cohere Inc.)* | Data EHR + permintaan order pencitraan (CCTA, stres nuklir, eko) untuk kesesuaian **ACC Appropriate Use Criteria** | Software manajemen utilisasi (*prior authorization*), bukan SaMD. | *Point-of-order* EHR/payer portal. |
| **Cadence Care** *(RPM)* | Perangkat rumah seluler (manset TD, timbangan, SpO2, glukosa) + EHR untuk titrasi GDMT gagal jantung/hipertensi/T2DM | Layanan klinis virtual dengan periferal berizin FDA (bukan classifier PJK). | Integrasi dua arah dengan EHR sistem kesehatan; pemantauan tim klinis 24/7. |

---

## 3. Standar Validasi ML, Arsitektur Produksi & Regulasi (2024–2026)

### 3.1 Standar Evaluasi & Validitas Klinis (`TRIPOD+AI` & `PROBAST+AI`)

- **TRIPOD+AI** (Collins et al., *BMJ* 16 Apr 2024, `10.1136/bmj-2023-078378`): Menggantikan TRIPOD 2015 dengan **27 item checklist** untuk model regresi maupun ML/AI, mencakup keadilan algoritmik/sub-grup, keterlibatan pasien (PPI), *open science*, kalkulasi ukuran sampel, kalibrasi, utilitas klinis, dan spesifikasi implementasi.
- **PROBAST+AI** (Moons et al., *BMJ* 24 Mar 2025, `10.1136/bmj-2024-082505`): Instrumen risiko bias 4 domain yang secara eksplisit menandai kegagalan ML: *leakage* prapemrosesan, baris duplikat, optimisme tanpa *nested CV/bootstrap*, probabilitas tidak terkalibrasi, dan bias demografi. Evaluasi klinis prospektif mengacu pada **DECIDE-AI (2022)** dan **CONSORT-AI / SPIRIT-AI**.
- **Kalibrasi vs Diskriminasi:**
  - *Diskriminasi:* **AUROC** (dengan 95% CI DeLong/bootstrap) dan **AUPRC** (penting saat prevalensi rendah).
  - *Kalibrasi:* **Rasio O:E / CITL** (ideal `1.0` / `0.0`), **Calibration Slope** (ideal `1.0`), kurva kalibrasi fleksibel (**LOESS/spline**, bukan Hosmer-Lemeshow), **Brier Score**, dan **ICI** (*Integrated Calibration Index*, lebih disukai dari ECE bin tetap).
- **Utilitas Klinis — *Decision Curve Analysis* (DCA, Vickers & Elkin):**

$$
\text{Net Benefit}(p_t) = \frac{\text{TP}}{N} - \frac{\text{FP}}{N}\left(\frac{p_t}{1 - p_t}\right)
$$

  Model dengan AUROC `0.90` namun tidak terkalibrasi tetap dapat menghasilkan **Net Benefit negatif** (lebih buruk daripada strategi *"Treat All"* atau *"Treat None"*) pada ambang keputusan klinis $p_t$. Threshold tidak boleh dipatok buta di `0.50`, melainkan melaporkan Sensitivitas, Spesifisitas, PPV, NPV, LR+/LR− pada titik *rule-out* (mis. `<5%`) dan *rule-in*.
- **Cacat Terdokumentasi Dataset UCI Cleveland 1988 / Kaggle 1.025 Baris:** Audit literatur (*CARDIA-TR*, Karakaya, *Diagnostics* Nov 2026; Er & Cifci, *Diagnostics* Nov 2026; *PLoS ONE* Des 2026) menegaskan enam kelemahan fatal benchmark ini: (1) kebocoran duplikasi ekstrem (723 duplikat di atas 302 unik → akurasi palsu 98–100%), (2) bias spektrum rujukan angiografi 1981–1984 (prevalensi 46–54%), (3) ketiadaan prediktor modern & kebocoran tes hilir (`ca`, `thal`), (4) korupsi salinan cermin Kaggle (inversi `target` & sentinel `ca=4`/`thal=0`), (5) sampel kecil (`n=302`, 68% pria) tak memadai untuk kalibrasi/audit sub-grup, serta (6) *preprocessing leakage*.

### 3.2 Arsitektur Produksi CDSS, Interoperabilitas & LLM Guardrails

Industri menggantikan form web mandiri (*standalone*) dengan integrasi EHR berbasis tiga standar HL7: **HL7 FHIR R4 (4.0.1)** (juga standar nasional **SATUSEHAT**), **SMART on FHIR (App Launch v2.2.0)**, dan **CDS Hooks (STU 2.0)** (`patient-view`, `order-select`, `order-sign` + *override reason tracking*).

```mermaid
flowchart LR
    EHR["EHR / SATUSEHAT (HL7 FHIR R4)"] -- "CDS Hooks prefetch / SMART v2.2" --> GATE["Schema & OOD Gate + Red-Flag Bypass Akut"]
    GATE --> DET["Deterministic Risk Engine (PREVENT / RF-CL / Calibrated ONNX)"]
    GATE --> RAG["Hybrid RAG Pedoman (AHA, ESC, PERKI, PNPK)"]
    DET --> LLM["LLM Synthesizer (Schema Pydantic + Sitasi Kelas I-III)"]
    RAG --> LLM
    LLM --> CHK["Guardrail & NLI Faithfulness Check"]
    CHK --> UI["Clinician Cockpit (HITL Override + Card)"]
    UI --> LOG["Immutable Audit Log (FHIR AuditEvent & Provenance)"]
```

Prinsip wajib arsitektur LLM klinis produksi:
1. **Pemisahan Tegas:** **Jangan pernah** meminta LLM menghitung probabilitas/skor risiko. Kalkulasi dijalankan deterministik; LLM hanya menyintesis narasi, komunikasi, dan rujukan pedoman.
2. **Hybrid RAG Bersitasi & *Abstention*:** Indeks pedoman berversi (ESC 2024 CCS, ACC/AHA 2025 ACS, AHA PREVENT, PERKI/PNPK) menyimpan metadata *Class of Recommendation* (`I/IIa/IIb/III`) dan *Level of Evidence* (`A/B/C`); sistem wajib menolak menjawab jika bukti tidak ditemukan.
3. ***Deterministic Red-Flag Bypass*:** Sinyal bahaya akut (mis. elevasi ST, hemodinamik tidak stabil, troponin naik) melewati antrean LLM untuk menampilkan peringatan eskalasi darurat instan.
4. **Mitigasi Halusinasi, *Sycophancy* & *Automation Bias*:** Validasi schema JSON/Pydantic, verifikasi NLI kesesuaian klaim terhadap teks sumber, uji adversarial terhadap *leading prompts*, dan audit vignet klinis oleh dokter.
5. **Privasi & *Audit Trail*:** *PHI scrubbing / pseudonymization gateway* sebelum pemanggilan API eksternal, BAA & kebijakan *Zero-Data-Retention* (ZDR) atau *in-region/on-prem hosting*, serta log *append-only* (`AuditEvent`/`Provenance`) termasuk keputusan akhir dan alasan *override* dokter.

### 3.3 Batas Regulasi Global & Indonesia (2024–2026)

| Yurisdiksi / Kerangka | Status & Aturan Inti (2024–2026) | Implikasi Langsung bagi Proyek Ini |
|---|---|---|
| **AS — FDA CDS Guidance** (Final Sep 2022; revisi **Jan 2026**) | 4 kriteria kumulatif *Non-Device CDS* (khusus HCP, non-sinyal/citra, informasi medis, dan basis dapat ditinjau independen oleh dokter). Revisi Jan 2026 hanya memberi diskresi penegakan pada *rekomendasi tunggal* bila memang hanya ada satu opsi klinis tepat. | **Skor probabilitas penyakit ML memicu status SaMD** (gagal Kriteria 3 & 4; SHAP *post-hoc* tidak menjadikan *black-box* dapat diverifikasi independen). Tool untuk **pasien** otomatis berstatus *device*. |
| **AS — FDA PCCP & GMLP** | **PCCP Final Guidance (Des 2024)** untuk pembaruan model terotorisasi awal; **AI Lifecycle Draft Guidance (Jan 2025)**; **GMLP (2021)** & **ONC HTI-1 (2025+)** *(aturan atribut sumber EHR direvisi pada rule deregulasi ONC Okt 2026)*. | Model klinis wajib punya *model card*, kontrol drift, dan validasi independen pascapemasaran. |
| **Uni Eropa — EU AI Act + MDR** | Perangkat medis AI (MDR Rule 11, umumnya Class IIa/IIb/III) = **High-Risk AI** ganda (**MDCG 2025-6**, Jun 2025). Melalui *Digital Omnibus* (**Reg. (EU) 2026/1744**), tenggat kepatuhan perangkat medis Annex I disesuaikan ke **2 Agustus 2028** (Annex III berlaku sejak 2 Agt 2026 / fase lanjut 2027). | Membutuhkan QMS terintegrasi, log otomatis, pengawasan manusia aktif, dan dokumentasi teknis lengkap. |
| **Indonesia — UU PDP No. 27/2022** *(efektif penuh Okt 2024)* | Data kesehatan = **Data Pribadi Spesifik** (Ps. 4(2)(a)). Mewajibkan dasar hukum/persetujuan eksplisit (Ps. 20), **DPIA** (Ps. 34), notifikasi kebocoran **3×24 jam** (Ps. 46), serta pembatasan **transfer data lintas batas** (Ps. 56). | Mengirim data klinis pasien nyata ke API LLM luar negeri memerlukan gateway pseudonimisasi/persetujuan eksplisit, DPIA, dan jaminan perlindungan setara. |
| **Indonesia — SATUSEHAT & SaMD** | **Permenkes 24/2022**, **UU Kesehatan 17/2023**, & **PP 28/2024** mewajibkan RME terhubung **SATUSEHAT (HL7 FHIR R4)** dengan kode **ICD-10, ICD-9-CM, SNOMED-CT, LOINC, KFA**. Otoritas izin edar **SaMD (*Alat Kesehatan*) adalah Kemenkes RI — Ditjen Farmalkes** (**bukan BPOM**; Permenkes 62/2017 & 14/2021). Tersedia **Kemenkes Regulatory Sandbox** (`KMK HK.01.07/MENKES/1280/2023`) & pedoman etika **SE Menkominfo 9/2023**. | Pengembangan menuju produk klinis di Indonesia harus mengarah ke integrasi SATUSEHAT dan jalur sandbox/izin edar Ditjen Farmalkes. |

---

## 4. Gap Analysis & Lima Pelajaran Strategis Posisi Produk

| Dimensi | Kondisi Proyek Lama (`heart.csv`) | Standar Industri (2026) | Celah Utama |
|---|---|---|---|
| **Problem Framing** | Campuran skrining primer + stress ECG + fluoroskopi/nuklir invasif | 1 gerbang tegas (Preventive **PREVENT/SCORE2/JAKVAS** *atau* Symptomatic **ESC 2024 RF-CL**) | *Stage conflation* & *downstream leakage* |
| **Data & Label** | 288 baris (UCI 1988), inversi `target` & tukar `cp`/`thal` | Kohort modern multi-pusat ribuan–jutaan pasien + validasi lokal | Prediksi klinis terbalik 180° |
| **Validasi & Kalibrasi** | Holdout `N=58` non-stratifikasi, Brier `0.1306`, threshold `0.5` | *Nested CV*, O:E/slope/LOESS/ICI, DCA Net Benefit, fairness | Klaim UI bertentangan dengan fakta artefak |
| **LLM & Guardrails** | HTTP 200 tidak di-`return`; prompt 4 fitur tanpa RAG/schema | *Deterministic engine* + Hybrid RAG bersitasi + Pydantic + *red-flag bypass* | Fitur LLM mati total & tanpa kontrol keselamatan |
| **Alur Kerja & Regulasi** | Form manual Streamlit; belum patuh UU PDP/SATUSEHAT; CI merah | **FHIR R4 / SMART on FHIR / CDS Hooks / SATUSEHAT**; jalur SaMD jelas | Risiko adopsi rendah & pelanggaran batas regulasi |

> [!IMPORTANT]
> **Lima Pelajaran Strategis Industri (2026) — Ditindaklanjuti di [Problem Framing Final v2.0](./problem_framing.md):**
> 1. **Pisahkan tahap klinis secara tegas** — satu model hanya untuk satu gerbang keputusan (pencegahan primer *atau* *pre-test likelihood* simtomatik).
> 2. **Fitur tabular memiliki batas langit-langit diagnostik** — studi **CONFIRM2 (2026)** menunjukkan model faktor risiko klinis saja mencapai AUC MACE ~`0.63`, sedangkan AI plak CCTA mencapai `0.76`.
> 3. **Endpoint klinis telah bergeser melampaui stenosis >50%** — **ORFAN (2024)** dan **CONFIRM2 (2026)** membuktikan mayoritas kejadian fatal justru terjadi pada plak non-obstruktif dan inflamasi koroner.
> 4. **Batas regulasi sangat tegas** — classifier diagnosis mandiri membutuhkan izin SaMD dengan validasi multisenter tersamar (*CorVista* `N=1.816`, *CaRi-Heart* `N=40.091`); CDS non-device menuntut transparansi bukti independen (bukan SHAP *black-box*).
> 5. **Integrasi alur kerja lebih menentukan dampak klinis daripada AUC retrospektif** — bukti RCT menunjukkan alat berakurasi tinggi tetap bisa netral bila adopsi alur kerja macet (**TRICORDER**, *Lancet* Feb 2026) atau dampak keputusan kurang bertenaga (**PROTEUS**, *NEJM AI* Nov 2024), sedangkan solusi yang menyatu dalam *pathway* klinis sukses di skala nasional (**HeartFlow PRECISE** & **FISH&CHIPS**).

**Tindak Lanjut:** Seluruh temuan riset ini telah diterjemahkan menjadi spesifikasi ruang lingkup, kontrak input T₀, dan *Data Acceptance Criteria (DAC-1 s.d. DAC-6)* di **[docs/problem_framing.md](./problem_framing.md)** sebagai landasan untuk Tahap 2 (*Data Availability Audit & Solution Design*).
