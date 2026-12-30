# Puff Splatting

Code of the article "Zero-Shot Methane Source Attribution With a Wind Sensor Calibrated by the Gas It Helps to Trace" and of its
supplementary material. The method assigns methane releases to candidate sources with a fixed sensor network. A differentiable renderer
draws the plumes as Gaussian puffs, the measured gas calibrates the heading and the clock of the wind sensor, and a set network that is
trained only on virtual well pads gives the probability and the rate of each source.

The code computes the tables and figures of the article and of the supplementary material from public data. Data, results, and trained
weights are not included and are created by the commands below.

## Contents

| Path | Content |
|---|---|
| `puffsplat/` | method, compared methods, loaders of the field records, and scores |
| `experiments/` | one script for each experiment |
| `figures/` | collection of the plotted values and one script for each figure |
| `third_party/` | license of the program from which `puffsplat/mdlq.py` was ported |
| `run_all.sh` | complete sequence of the commands |

Modules in `puffsplat/`:

| Module | Content |
|---|---|
| `paths.py` | folders of the data, of the intermediate files, and of the results |
| `sites.py` | five field records in a common structure, removal of the background, spread coefficients |
| `renderer.py` | differentiable puff renderer for point sensors, beams, means of five minutes, and the maximum of all instruments |
| `wind_search.py` | explained share, search of heading and clock, test for large corrections |
| `virtual_pads.py` | virtual pads with the errors of the training |
| `set_network.py` | wind sweep, input, architecture, training, and use of the set network |
| `refinement.py`, `method.py` | joint refinement, complete method |
| `dispersion_methods.py`, `mdlq.py`, `pad_networks.py` | 17 compared methods |
| `metrics.py`, `evaluation.py` | scores, scale factors, paired block bootstrap |

## Environment

Python 3.13 with the packages in `requirements.txt`, and R with the packages `zoo` and `lubridate` for one step of the preparation.
The scripts were written for Linux and run on the CPU.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The figures use the font Inter. Place its TrueType files as `Inter-Regular.ttf`, `Inter-SemiBold.ttf`, and `Inter-Bold.ttf` in `figures/`,
or install the font. Without it, matplotlib uses DejaVu Sans.

## Data

### Download

All field data are public. Clone the four repositories into `data/`:

```
mkdir -p data && cd data
git clone https://github.com/wsdaniels/DLQ && git -C DLQ checkout d289f32
git clone https://github.com/wsdaniels/MDLQ && git -C MDLQ checkout 37b9596
git clone https://github.com/Hammerling-Research-Group/FastGaussianPuff && git -C FastGaussianPuff checkout 56f84e7
git clone https://github.com/Lcartwright94/BayesianAT && git -C BayesianAT checkout b309b09
cd ..
```

| Folder | Used for | License of the source |
|---|---|---|
| `DLQ` | METEC 2022 and the month record: readings, wind, metered releases, published simulations | MIT |
| `MDLQ` | METEC 2024: readings, wind, metered releases, published simulations | MIT |
| `FastGaussianPuff` | wind at METEC from January 28 to April 15, 2022, for the virtual pads | MIT |
| `BayesianAT` | Ginninderra A and B, data of Geoscience Australia (https://doi.org/10.26186/5cb7f14abd710), also at https://doi.org/10.5281/zenodo.2645929; the programs in the repository are not used | data: CC BY 4.0 (Geoscience Australia), see `Scripts/README.md` there |

The folders can be changed with the environment variables `PUFFSPLAT_DATA`, `PUFFSPLAT_CACHE`, `PUFFSPLAT_RESULTS`, and
`PUFFSPLAT_FIGURES`. By default, they are `data/`, `cache/`, `results/`, and `results/figures/` in this folder. The intermediate files in
`cache/` need about 7 GB.

### Files that are read

The files are used as they are in the repositories and do not have to be converted.

| File in `data/` | Content and format |
|---|---|
| `DLQ/input_data/ADED_data_clean_SAMPLE.csv` | METEC 2022, one row for each sensor and minute (UTC): `time`, `name`, `methane` (ppm), `wind.speed` (m/s), `wind.direction` (degrees, direction from which the wind blows) |
| `DLQ/input_data/leak_data.csv` | releases of 2022: `tc_EquipmentGroupID`, `tc_ExpStartDatetime`, `tc_ExpEndDatetime` (UTC), `tc_C1MassFlow` (g/h) |
| `DLQ/input_data/sensor_locations.csv`, `source_locations.csv` | `name`, `lat`, `lon` (degrees), `height` (m) |
| `DLQ/output_data/DLQ_output.RData` | month record: minute (`event.mask`), maximum of all sensors above the background (`max.obs`, ppm), wind (`WS` in m/s, `WD` in radians, mathematical angle toward which the wind blows) |
| `DLQ/output_data/simulation_output_SAMPLE.RData` | METEC 2022: readings and published simulations, minutes x sensors for each source (for MDLQ only) |
| `MDLQ/input_data/input_data_SAMPLE.RData` | METEC 2024: `times`, readings `obs` (minutes x sensors, ppm), wind `WS` and `WD` as above, published simulations for each source |
| `MDLQ/input_data/ground_truth.RData` | releases of 2024: `start`, `end`, and the rate of each source (`EG4W`, `EG4S`, `EG4T`, `EG5W`, `EG5S`, kg/h) |
| `MDLQ/input_data/sensor_locations.csv`, `source_locations.csv` | as for DLQ |
| `MDLQ/output_data/MDLQ_output_30min_interval_30min_step_SAMPLE.RData` | published rates of MDLQ, only for the check of the port in `further_checks` |
| `DLQ/code/HELPER_spike_detection_algorithm.R`, `MDLQ/code/HELPER_functions.R` | functions that remove the background in the input of MDLQ |
| `FastGaussianPuff/tests/regression/in/wind_median.csv` | `timestamp`, `wind_speed` (m/s), `wind_dir` (degrees, from which the wind blows), one row for each minute |
| `BayesianAT/Scripts/GA-inversion-data-1.csv`, `GA-inversion-data-2.csv` | Ginninderra A and B, one row for each instrument and five minutes: `Time` (read as local time), `inst_no`, `inst_name`, `inst_group`, position (`x1`, `y1`, `z`, for beams also the other end `x2`, `y2`, m), `Concentration` (ppm), `release_rate` (g/min), `wind_speed` (m/s), `wind_dir` (degrees, from which the wind blows) |

`puffsplat/sites.py` brings the five records into one structure, which is described at the top of the module. To use another site, a function
has to return the same structure through `pack()`.

### Records

The following command loads the five records and prints their windows and scored windows:

```
python -c "from puffsplat import evaluation as ev; [print(k, len(d['ok']), d['ok'].sum()) for k, d in ev.metered().items()]"
```

| Key | Record | Windows | Scored | Role |
|---|---|---|---|---|
| `22` | METEC 2022, May 9 to 15 | 335 | 335 | design of the method, sizes of the errors in the virtual pads |
| `24` | METEC 2024, February 12 to 19 | 344 | 344 | comparison of variants during the development |
| `M` | month record, April 17 to May 15, 2022, maximum of all sensors only | 1380 | 1044 | evaluation |
| `G1` | Ginninderra A, May 21 to June 7, 2015 | 826 | 259 | evaluation |
| `G2` | Ginninderra B, June 8 to 12, 2015 | 214 | 103 | evaluation |

## Conditions of the experiments

**Training data.** The set network is trained only on virtual records. The files 0 to 31 (15 360 records of three hours) are used for the
training. After each epoch, the scores for the files 32 and 33 and for METEC 2022 are printed, which do not influence the training. The wind of the virtual pads ends before the field records of 2022
begin. The pad-specific models are trained separately for each field record with virtual records of its layout and wind (8000 for each METEC record
and 5000 for each Ginninderra period).

**Windows.** All methods return a rate and a detection score for each window of 30 minutes and each candidate source. A window is scored
if at least one instrument reports and, at Ginninderra, the metered rate is known for more than half of the window. The seven days of
METEC 2022 also belong to the month record, where they are not scored. At Ginninderra, the candidates are the release point and four
positions without equipment at a distance of 30 m.

**Trainings.** Puff Splatting and the pad-specific models have three trainings with the seeds 0, 1, and 2. The scores are computed for each
training and then averaged over the trainings. The mean of the five records gives each record the same weight.

**Scores.** The average precision is computed over all combinations of scored window and source in a record. The relative rate error is the
mean absolute error divided by the mean metered rate. Before the error is computed, the rates of each method are multiplied by one factor, which is
the ratio of metered to estimated gas in METEC 2022 or, for METEC 2022, in METEC 2024.

**Intervals.** The differences between the methods have intervals from a paired bootstrap with 1000 samples of blocks of six hours within
each record. The Holm correction is applied to the 17 tests of the mean difference.

**Two versions of the wind search.** `version=1` was defined before the first evaluation, and `version=2` is used unless a table states otherwise.

Main settings and their place in the code:

| Setting | Value | Place |
|---|---|---|
| Age groups of the puffs | 20 groups up to 480 s | `AGE`, `EDGE` in `renderer.py` |
| Spread coefficients | Table S-I | `dispersion()` in `sites.py` |
| Times per minute in the renderer | two (15 s and 45 s), but one (30 s) in the wind search, in the reference with the renderer, and in the training signals of the Transformer for six hours | argument `sub` |
| Clear windows | largest reading above 1 ppm, at least 12 windows | `clear_windows()` in `wind_search.py` |
| Windows of the wind search | 100, or 800 divided by the number of signals if this is larger | `search_wind_pose()` in `wind_search.py` |
| Threshold for large corrections | 2.5 for headings more than 45 degrees from the recorded one | `THRESHOLD` in `wind_search.py` |
| Clock offsets for Table III and Fig. 4(a) and (c) | -0.5, 0, 0, 3, and 4 min for `24`, `22`, `M`, `G1`, and `G2` | `CLOCK` in `experiments/common.py` |
| Errors of the virtual records | Table S-XI | `ERRORS` in `virtual_pads.py` |
| Wind sweep, windows read together | -30 to 30 degrees in steps of 15 degrees, 12 windows | `ANGLES`, `CONTEXT` in `set_network.py` |
| Variants of the set network, files, and epochs | Tables S-XXVI and S-XXVII | `VARIANTS` in `experiments/train_set_networks.py` |
| Joint refinement | Section S-IV-C | top of `refinement.py` |
| Pad-specific models | Section S-VI-C | `pad_networks.py`, `experiments/run_pad_networks.py` |

## Commands

Run all commands in this folder. `bash run_all.sh` executes the complete sequence. The training of the networks and the joint refinement
take most of the time. Several scripts accept the keys of the records as an argument, so that the work can be divided, e.g.,
`python -m experiments.run_puff_splatting 24,22`. Existing files in `cache/` are used again, so delete them after a change of the settings.

1. Prepare the input of MDLQ for the two METEC weeks:

   ```
   Rscript experiments/prepare_mdlq_inputs.R data cache
   python -m experiments.prepare_mdlq_inputs
   ```

2. Make the virtual records and train the set network and its variants:

   ```
   python -m experiments.make_virtual_records
   python -m experiments.train_set_networks
   ```

3. Compute the estimates of all methods and their scores:

   ```
   python -m experiments.run_puff_splatting
   python -m experiments.run_dispersion_methods
   python -m experiments.run_pad_networks
   python -m experiments.compare_methods
   ```

4. Run the other experiments in the order of `run_all.sh`. `heading_search` comes before `heading_references`, `heading_data`, and
   `window_headings`, and `run_pad_networks` comes before `wind_faults`.
5. Draw the figures after all experiments:

   ```
   python -m figures.collect_values
   python -m figures.fig1_method        # fig2_scenes, fig3_compare, fig4_wind, fig5_why, fig6_month
   ```

## Results

| Location | Content |
|---|---|
| `cache/virtual/`, `cache/*.pt` | virtual records, trained weights |
| `results/estimates/` | rates and detection scores for each method, record, and training |
| `results/tables/` | tables as CSV files, named by their number in the article (`table_4_...`) or the supplementary material (`table_S13_...`) |
| `results/figures/` | figures as PDF files |

| Script in `experiments/` | Tables and figures |
|---|---|
| `compare_methods` | Table IV, Tables S-V, S-XII to S-XIX, S-XXIII, S-XXX, Fig. 3 |
| `renderer_check` | Section S-I-B |
| `heading_search` | Table III, Tables S-II, S-VI, S-VIII, Fig. 4(a) to (c) |
| `heading_references` | Table S-VII, Fig. 4(c) |
| `heading_data` | Tables S-IV, S-IX, Fig. 6(c) |
| `large_corrections` | Table S-III |
| `error_sizes` | Table S-X |
| `wind_faults` | Table S-XXVIII, Fig. 4(e) to (g) |
| `sensor_turn` | Table S-XXIX, Fig. 4(d) |
| `separate_corrections` | Tables S-XXI, S-XXII |
| `window_headings` | Table S-XXIV |
| `long_input` | Table S-XXV |
| `test_pad_training` | Table S-XXVI |
| `network_variants` | Table S-XXVII, Fig. 5(b) |
| `negative_controls` | Table S-XXXI |
| `candidate_list` | Tables S-XX, S-XXXIV, S-XXXV |
| `averaging_and_positions` | Table S-XXXII |
| `growing_record` | Table S-XXXIII, last row of Table IV |
| `further_checks` | Sections S-II-A, S-VI-A (port of MDLQ), S-VIII-F, S-VIII-G |

The numbers of releases in Table S-XVI are printed by `figures.collect_values`. Tables I, II, S-I, and S-XI describe the literature, the
records, and the settings.

All random choices have fixed seeds. The joint refinement is sensitive to rounding, so single scores can differ slightly from the published
values on another computer or with other package versions.

## Third-party code

`puffsplat/mdlq.py` is a port of the sampler in `code/HELPER_MCMC.R` of MDLQ. Its MIT License is in `third_party/MDLQ_LICENSE`.
`experiments/prepare_mdlq_inputs.R` calls functions of DLQ and MDLQ from the cloned repositories.
