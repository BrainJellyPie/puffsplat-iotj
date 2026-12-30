# Removes the background from the readings of the two METEC weeks with the functions of DLQ and MDLQ.
# Usage: Rscript experiments/prepare_mdlq_inputs.R [data folder] [cache folder]
suppressPackageStartupMessages({library(zoo); library(lubridate)})
folders <- commandArgs(trailingOnly = TRUE)
data_folder <- if (length(folders) > 0) folders[1] else "data"
cache_folder <- if (length(folders) > 1) folders[2] else "cache"
dir.create(cache_folder, showWarnings = FALSE)
source(file.path(data_folder, "DLQ/code/HELPER_spike_detection_algorithm.R"))
source(file.path(data_folder, "MDLQ/code/HELPER_functions.R"))

inputs <- c("24" = "MDLQ/input_data/input_data_SAMPLE.RData", "22" = "DLQ/output_data/simulation_output_SAMPLE.RData")
for (key in names(inputs)) {
  data <- readRDS(file.path(data_folder, inputs[[key]]))
  half_hours <- which(minute(data$times) %in% c(0, 30))
  keep <- min(half_hours):max(half_hours)
  times <- data$times[keep]          # remove.background reads this variable
  obs <- na.approx(as.matrix(data$obs[keep, ]), na.rm = FALSE, maxgap = 10)
  colnames(obs) <- colnames(data$obs)
  obs <- remove.background(obs, gap.time = 30)
  write.csv(data.frame(t = as.numeric(times), obs, check.names = FALSE),
            file.path(cache_folder, paste0("background_", key, ".csv")), row.names = FALSE)
}
