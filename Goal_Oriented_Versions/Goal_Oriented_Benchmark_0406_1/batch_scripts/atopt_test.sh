#!/bin/bash
#SBATCH -J atopt_article
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

module purge
module load anaconda3/2023.09-0-aqbc
eval "$(conda shell.bash hook)"

conda activate atopt-env
export PYTHONNOUSERSITE=1

cd ~/Goal_Oriented_Benchmark

python -u scripts/main_benchmark.py --problem article_examples --debug
