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

n_list=($(seq 3 45))
wr_list=(0.3 0.5)
half=(0 1)

NPROC=$(getconf _NPROCESSORS_ONLN)

log_info "Using $NPROC CPU cores to run each instance \
  (benchmark running sequentially)."
log_info "Saving results to: $OUTPUT_FILE"

# ---------------------------------------------------------
# Generate parameter list and run in sequentially
# ---------------------------------------------------------

log_info "Running benchmarks..."

# Util function
total=$((${#n_list[@]} * ${#wr_list[@]} * ${#half[@]}))

progress_bar() {
	local progress=$1
	local total=$2
	local parameters=$3
	local width=60

	local filled=$((progress * width / total))
	local empty=$((width - filled))

	printf "\r["
	printf "%${filled}s" | tr " " "#"
	printf "%${empty}s" | tr " " "-"
	printf "] %d/%d" "$progress" "$total"
	printf " %s" "$parameters"
}

# Header
echo "n,wr,w,half,tv0,tv1,time0,time1" >"$OUTPUT_FILE"

# Create parameter list and run benchmarks sequentially
i=1
for n in "${n_list[@]}"; do
	for wr in "${wr_list[@]}"; do
		for h in "${half[@]}"; do
			python3 "$SCRIPT_DIR/one.py" \
				-n "$n" \
				-wr "$wr" \
				--half "$h" \
				>>"$OUTPUT_FILE"

			progress_bar $i $total "n=$n, wr=$wr, half=$h"
			i=$((i + 1))
		done
	done
done

echo ""
log_success "Raw results saved."
