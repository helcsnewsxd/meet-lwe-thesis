#!/bin/bash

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
# Get script directory (stable even when called externally)
# ---------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------

if [[ $# -lt 1 ]]; then
	echo "Use: full.sh <FILENAME> [SEED]"
	exit 1
fi

FILENAME="$1"
SEED="${2:-42}"

OUTPUT_FILE="$SCRIPT_DIR/$FILENAME"

# ---------------------------------------------------------
# Parameters
# ---------------------------------------------------------

cnt_test=100
n_list=$(seq 3 1000)
q_list=(2048 4096 8383489)
case=(0 1)
boundary_case=(0 1)

NPROC=$(getconf _NPROCESSORS_ONLN)

log_info "Using $NPROC CPU cores via GNU Parallel"
log_info "Saving results to: $OUTPUT_FILE"

# ---------------------------------------------------------
# Generate parameter list and run in parallel
# ---------------------------------------------------------

log_info "Running benchmarks..."

# Header
echo "n,q,case,has_boundary,cnt_ops,runtime" >"$OUTPUT_FILE"

# Create parameter list on the fly and pipe to parallel
{
	for n in $n_list; do
		for q in "${q_list[@]}"; do
			for c in "${case[@]}"; do
				for b in "${boundary_case[@]}"; do
					echo "$n $q $c $b"
				done
			done
		done
	done
} | parallel --colsep ' ' --bar -j "$NPROC" \
	python3 "$SCRIPT_DIR/one.py" -n {1} -q {2} -c {3} -b {4} --cnt_test "$cnt_test" --seed "$SEED" \
	>>"$OUTPUT_FILE"

log_success "Raw results saved."

# ---------------------------------------------------------
# Sort the output (skip the header)
# ---------------------------------------------------------

log_info "Sorting results by (n,q,c,b)..."

{
	head -n 1 "$OUTPUT_FILE"
	tail -n +2 "$OUTPUT_FILE" | sort -t',' -k1,1n -k2,2n -k3,3n -k4,4n
} >"$OUTPUT_FILE.sorted"

mv "$OUTPUT_FILE.sorted" "$OUTPUT_FILE"

log_success "Done! Final sorted file: $OUTPUT_FILE"
