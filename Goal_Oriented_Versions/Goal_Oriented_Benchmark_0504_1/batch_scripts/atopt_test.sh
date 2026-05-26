#!/bin/bash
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

python -u scripts/main_benchmark.py \
  --problem article_examples \
  --output-dir outputs/0504_standard_exact \
  --mesh-pattern standard \
  --load-discretization exact

python -u scripts/main_benchmark.py \
  --problem article_examples \
  --output-dir outputs/0504_cross_exact \
  --mesh-pattern cross_4tri \
  --load-discretization exact

python -u scripts/main_benchmark.py \
  --problem article_examples \
  --output-dir outputs/0504_standard_diagnostic_load \
  --mesh-pattern standard \
  --load-discretization facet_midpoint

python -u scripts/main_benchmark.py \
  --problem article_examples \
  --output-dir outputs/0504_cross_diagnostic_load \
  --mesh-pattern cross_4tri \
  --load-discretization facet_midpoint
