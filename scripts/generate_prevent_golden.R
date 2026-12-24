#!/usr/bin/env Rscript
# Reproducibility script to regenerate tests/fixtures/prevent_golden_cases.json
# Requires CRAN preventr >= 0.12.2 (includes Oct 14, 2026 HbA1c erratum, PMID: 42872321).

if (!requireNamespace("preventr", quietly = TRUE)) {
  stop("Package 'preventr' (>= 0.12.2) is required. Install via install.packages('preventr').")
}
if (utils::packageVersion("preventr") < "0.12.2") {
  stop("preventr >= 0.12.2 is required to reflect the Oct 14, 2026 HbA1c erratum.")
}
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("Package 'jsonlite' is required.")
}

base_patient <- list(
  age = 50,
  sbp = 160,
  bp_tx = TRUE,
  total_c = 200,
  hdl_c = 45,
  statin = FALSE,
  dm = TRUE,
  smoking = FALSE,
  egfr = 90,
  bmi = 35
)

cases <- list()
for (sex in c("female", "male")) {
  for (variant in c("base", "hba1c", "uacr")) {
    args <- c(base_patient, list(sex = sex, time = "both", quiet = TRUE))
    if (variant == "hba1c") args$hba1c <- 9.2
    if (variant == "uacr") args$uacr <- 92
    res <- do.call(preventr::estimate_risk, args)
    for (horizon_key in c("risk_est_10yr", "risk_est_30yr")) {
      row <- res[[horizon_key]][1, ]
      cases[[length(cases) + 1]] <- list(
        id = paste(variant, row$over_years, sex, sep = "_"),
        variant = variant,
        horizon_years = as.integer(row$over_years),
        patient = list(
          age_years = as.integer(base_patient$age),
          sex = sex,
          sbp_mmhg = base_patient$sbp,
          dbp_mmhg = 90,
          bp_meds = base_patient$bp_tx,
          total_chol_mg_dl = base_patient$total_c,
          hdl_chol_mg_dl = base_patient$hdl_c,
          statin_use = base_patient$statin,
          diabetes_hx = base_patient$dm,
          smoking_status = "never",
          egfr_ckdepi2021 = base_patient$egfr,
          bmi_kg_m2 = base_patient$bmi,
          hba1c_pct = if (variant == "hba1c") 9.2 else NULL,
          uacr_mg_g = if (variant == "uacr") 92.0 else NULL
        ),
        expected = list(
          total_cvd = row$total_cvd,
          ascvd = row$ascvd,
          heart_failure = row$heart_failure,
          chd = row$chd,
          stroke = row$stroke
        )
      )
    }
  }
}

output <- list(
  oracle_package = paste0("preventr ", utils::packageVersion("preventr")),
  prevent_cases = cases
)
jsonlite::write_json(output, "tests/fixtures/prevent_golden_cases.generated.json", auto_unbox = TRUE, pretty = TRUE)
message("Wrote tests/fixtures/prevent_golden_cases.generated.json")
