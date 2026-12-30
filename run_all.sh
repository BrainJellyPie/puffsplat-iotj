#!/bin/bash
# Complete sequence of the computations, in the order in which the results depend on each other. See README.md for the data.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1

# 1. inputs
Rscript experiments/prepare_mdlq_inputs.R "${PUFFSPLAT_DATA:-data}" "${PUFFSPLAT_CACHE:-cache}"
python -m experiments.prepare_mdlq_inputs

# 2. training of the set network and of its variants
python -m experiments.make_virtual_records
python -m experiments.train_set_networks

# 3. estimates of all methods for the five records
python -m experiments.run_puff_splatting
python -m experiments.run_dispersion_methods
python -m experiments.run_pad_networks
python -m experiments.compare_methods

# 4. heading and clock
for name in renderer_check heading_search heading_references heading_data large_corrections error_sizes; do
    python -m experiments.$name
done

# 5. wrong wind records, variants, and dependence on data and site
for name in wind_faults sensor_turn separate_corrections window_headings network_variants long_input test_pad_training \
            negative_controls candidate_list averaging_and_positions growing_record further_checks; do
    python -m experiments.$name
done

# 6. figures
python -m figures.collect_values
for name in fig1_method fig2_scenes fig3_compare fig4_wind fig5_why fig6_month; do
    python -m figures.$name
done
