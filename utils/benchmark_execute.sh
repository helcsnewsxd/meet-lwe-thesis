#!/bin/bash
#SBATCH --job-name=benchmark
#SBATCH --mail-type=ALL
#SBATCH --mail-user=emanuel.nicolas.herrador@unc.edu.ar
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64

set -euo pipefail

# ---------------------------------------------------------
# Pretty logging
# ---------------------------------------------------------

GREEN="\033[1;32m"
BLUE="\033[1;34m"
YELLOW="\033[1;33m"
RESET="\033[0m"

log_info() { echo -e "${BLUE}[INFO]${RESET} $1"; }
log_success() { echo -e "${GREEN}[OK]${RESET} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${RESET} $1"; }

# ---------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------

if [[ $# -lt 2 ]]; then
	echo "Use: sbatch run.sh <ALGORITHM> <COMPUTER> [SLURM_FLAG]"
	exit 1
fi

ALGORITHM="$1"
COMPUTER="$2"
SLURM_FLAG="${3:-0}"

# ---------------------------------------------------------
# Environment setup
# ---------------------------------------------------------

log_info "Activating python 3.13.7 environment and time binary"

if [[ "$SLURM_FLAG" -eq 1 ]]; then
	source ~/miniconda3/etc/profile.d/conda.sh
	conda activate meet-lwe-thesis

	module load gcc spack-config parallel
	export PARALLEL_SKIP_CITATION=1
else
	export PYENV_ROOT="$HOME/.pyenv"
	export PATH="$PYENV_ROOT/bin:$PATH"
	eval "$(pyenv init -)"
	eval "$(pyenv virtualenv-init -)"

	pyenv activate meet-lwe-thesis
fi

python3 --version

log_success "Environment setup done"
echo "---------------------------------------------------------"

# ---------------------------------------------------------
# Setting up Numpy threading to use only one thread
# ---------------------------------------------------------

log_info "Setting up Numpy threading to use only one thread"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1

log_success "Numpy threading setup done"
echo "---------------------------------------------------------"

# ---------------------------------------------------------
# Run all benchmarks
# ---------------------------------------------------------

log_info "Running benchmarks"

for benchmark_dir in metrics/"$ALGORITHM"/benchmarks/*; do
	benchmark_script="${benchmark_dir}/full.sh"
	if [[ -f "$benchmark_script" ]]; then
		log_info "Executing benchmark script: $benchmark_script with seed 426156122622990717980293229455"
		chmod +x "$benchmark_script"
		"$benchmark_script" "data-${COMPUTER}.txt" 426156122622990717980293229455
		log_success "Finished benchmark script: $benchmark_script"
		echo "---------------------------------------------------------"
	else
		log_warn "No benchmark script found in directory: $benchmark_dir"
		echo "---------------------------------------------------------"
	fi
done

log_success "All benchmarks executed successfully"
