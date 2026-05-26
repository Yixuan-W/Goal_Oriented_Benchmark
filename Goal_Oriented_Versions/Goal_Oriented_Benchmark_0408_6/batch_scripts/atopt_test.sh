#!/bin/bash
#SBATCH -J atopt_article
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

module purge
module load anaconda3/2023.09-0-aqbc
eval "$(conda shell.bash hook)"
conda activate atopt-env

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONPATH=src

cd ~/Goal_Oriented_Benchmark || exit 1

for ml in 0.20 0.25 0.30 0.10; do
  tag="m${ml/./}"
  python -u scripts/main_benchmark.py \
    --problem example_4 \
    --fixed-only \
    --debug \
    --move-limit "$ml" \
    --output-dir "outputs/calibration/example_4_fixed_${tag}" || break
done
