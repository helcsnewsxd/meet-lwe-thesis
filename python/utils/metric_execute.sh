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
	echo "Use: sbatch run.sh <ALGORITHM> <CASE> <FILTER> <COMPUTER> <FULL_LOG> [SLURM_FLAG]"
	exit 1
fi

ALGORITHM="$1"
CASE="$2"
FILTER="$3"
COMPUTER="$4"
FULL_LOG="$5"
SLURM_FLAG="${6:-0}"

if [[ "${CASE}" != "balanced" && "${CASE}" != "unbalanced" ]]; then
	log_warn "CASE must be either 'balanced' or 'unbalanced'"
	exit 1
fi
if [[ "${FULL_LOG}" != 0 && "${FULL_LOG}" != 1 ]]; then
	log_warn "FULL_LOG must be either 0 or 1"
	exit 1
fi
if [[ "$(echo "$FILTER < 0 || $FILTER > 1" | bc)" -eq 1 ]]; then
	log_warn "FILTER must be a float between 0 and 1"
	exit 1
elif [[ "$(echo "$FILTER == 0" | bc)" -eq 1 ]]; then
	FILTER=""
else
	FILTER="--filter=${FILTER}"
fi

# ---------------------------------------------------------
# Environment setup
# ---------------------------------------------------------

log_info "Activating python 3.13.7 environment and time binary"

if [[ "$SLURM_FLAG" -eq 1 ]]; then
	source ~/miniconda3/etc/profile.d/conda.sh
	conda activate meet-lwe-thesis

	# source ~/spack/share/spack/setup-env.sh
	module load gcc spack-config
	# spack load time
else
	export PYENV_ROOT="$HOME/.pyenv"
	export PATH="$PYENV_ROOT/bin:$PATH"
	eval "$(pyenv init -)"
	eval "$(pyenv virtualenv-init -)"

	pyenv activate meet-lwe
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

	python3 utils/metric_data.py \
		"${ALGORITHM}" \
		"${instance_dir}" \
		--has_permutations \
		"${extra_flags}" \
		--metric_file "${metric_out}"

	log_success "${title} complete"
	echo "---------------------------------------------------------"
}

# ---------------------------------------------------------
# Run cases
# ---------------------------------------------------------

LOG_LEVEL="--log partial"
[[ "$FULL_LOG" -eq 1 ]] && LOG_LEVEL="--log full"

case "${CASE}" in
balanced)
	FLAGS="--flags=--balanced $LOG_LEVEL $FILTER"
	INSTANCE_DIR="instances/balanced"
	METRIC_OUT="results/${ALGORITHM}/balanced-${COMPUTER}.txt"
	TITLE="Balanced case"
	;;
unbalanced)
	FLAGS="--flags=$LOG_LEVEL $FILTER"
	INSTANCE_DIR="instances/unbalanced"
	METRIC_OUT="results/${ALGORITHM}/unbalanced-${COMPUTER}.txt"
	TITLE="Unbalanced case"
	;;
*)
	log_warn "Unknown CASE: ${CASE}"
	exit 1
	;;
esac

run_case "$TITLE" "$INSTANCE_DIR" "$FLAGS" "$METRIC_OUT"

log_success "All tasks completed successfully."
