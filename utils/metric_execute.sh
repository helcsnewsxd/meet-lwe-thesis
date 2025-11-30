#!/bin/bash
#SBATCH --job-name=algorithm_metric
#SBATCH --mail-type=ALL
#SBATCH --mail-user=emanuel.nicolas.herrador@unc.edu.ar
#SBATCH --partition=multi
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

	module load gcc spack-config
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
# Function to run one scenario
# ---------------------------------------------------------

run_case() {
	local title="$1"
	local instance_dir="$2"
	local extra_flags="$3"
	local metric_out="$4"

	log_info "Running: ${title}"

	python3 utils/get_solve_data.py \
		"src/${ALGORITHM}.py" \
		"${instance_dir}" \
		--permutations \
		${extra_flags} \
		--metrics "${metric_out}"

	log_success "${title} complete"
	echo "---------------------------------------------------------"
}

# ---------------------------------------------------------
# Run cases
# ---------------------------------------------------------

run_case \
	"Half case" \
	"tests/metric_instances/half" \
	'--flags=--half' \
	"metrics/${ALGORITHM}/half-${COMPUTER}.txt"

run_case \
	"General case" \
	"tests/metric_instances/general" \
	"" \
	"metrics/${ALGORITHM}/general-${COMPUTER}.txt"

log_success "All tasks completed successfully."
