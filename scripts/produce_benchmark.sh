#!/usr/bin/env bash
# Reproduce the 10-document benchmark subsamples used by the methodology
# experiments. Both invocations use median-split stratified sampling
# (small_representative_sample) with the canonical seed.
#
# Run from the repository root:
#   bash scripts/produce_benchmark.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# DocRED — the primary benchmark referenced by the paper.
python docred_data_processing/03_stratified_sampling.py \
    data/docred_clean.jsonl \
    data/docred_10_subsample.jsonl \
    --target-size 10 \
    --seed 42

# DWIE — the secondary benchmark used by config_dwie.yaml.
python docred_data_processing/03_stratified_sampling.py \
    data/dwie_processed.jsonl \
    data/dwie_10_subsample.jsonl \
    --target-size 10 \
    --seed 42
