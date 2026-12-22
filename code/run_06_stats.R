#!/usr/bin/env Rscript
# lme4 cross-check of the Python mixed models (H2 descriptive, H3a), plus
# BayesFactor for the paired comparisons (prereg item 17: BIC approximation
# is the Python route; this is the R validation).
# Usage: Rscript run_06_stats.R <cell_dir> <split.json> <discovery|confirmation|all>
suppressMessages({
  library(lme4); library(jsonlite)
  have_bf <- requireNamespace("BayesFactor", quietly = TRUE)
})
args <- commandArgs(trailingOnly = TRUE)
cell_dir <- args[1]; split_file <- args[2]; set <- args[3]

split <- fromJSON(split_file)
keep <- if (set == "all") c(split$discovery, split$confirmation) else split[[set]]
pad <- function(x) sprintf("%03d", as.integer(x))

perc <- read.csv(file.path(cell_dir, "percentages.csv"),
                 colClasses = c(subject = "character"))
amps <- read.csv(file.path(cell_dir, "amplitudes.csv"),
                 colClasses = c(subject = "character"))
perc <- subset(perc, subject %in% keep)
amps <- subset(amps, subject %in% keep)

soa <- c(MMN = 0.600, N170 = 1.5, N2pc = 1.5, N400 = 1.45, P3 = 1.5, ERN = 1.5)
perc$log_soa <- log(soa[perc$task])

cat("== H2 (descriptive; no modality covariate, prereg-pinned) ==\n")
m2 <- lmer(percentage ~ log_soa + (1 | subject), data = perc, REML = TRUE)
print(summary(m2)$coefficients)

cat("\n== H3a: log|amp| ~ log(trial) * comp_type + (log(trial)|subject) + (1|block) ==\n")
amps <- subset(amps, is.finite(amplitude) & trial_in_task > 0)
amps$logamp <- log(abs(amps$amplitude) + 1e-12)
amps$logtrial <- log(amps$trial_in_task)
m3 <- tryCatch(
  lmer(logamp ~ logtrial * comp_type + (logtrial | subject) + (1 | block),
       data = amps, REML = TRUE),
  error = function(e)
    lmer(logamp ~ logtrial * comp_type + (1 | subject), data = amps))
print(summary(m3)$coefficients)

if (have_bf) {
  cat("\n== BayesFactor: shared vs largest-specific percentage, per task ==\n")
  for (tk in unique(perc$task)) {
    g <- subset(perc, task == tk)
    bf <- BayesFactor::ttestBF(g$percentage, g$specific_percentage,
                               paired = TRUE)
    cat(sprintf("%-5s BF10 = %.3g\n", tk,
                exp(bf@bayesFactor$bf)))
  }
} else cat("\n(BayesFactor not installed; skipping BF cross-check)\n")
