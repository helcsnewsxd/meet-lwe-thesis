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
last_filled=-1
start_time=$(date +%s)

fmt_time() {
	local t=$1
	printf "%02d:%02d:%02d" $((t / 3600)) $((t % 3600 / 60)) $((t % 60))
}

progress_bar() {
	local progress=$1
	local total=$2
	local width=130

	local filled=$((progress * width / total))
	if [[ $filled -eq $last_filled && $progress -ne $total ]]; then
		return
	fi
	last_filled=$filled

	local empty=$((width - filled))

	# Time calculations
	local now=$(date +%s)
	local elapsed=$((now - start_time))

	if ((progress > 0)); then
		local eta=$((elapsed * (total - progress) / progress))
	else
		local eta=0
	fi

	local elapsed_str=$(fmt_time "$elapsed")
	local eta_str=$(fmt_time "$eta")

	printf "\r["
	printf "%${filled}s" | tr " " "#"
	printf "%${empty}s" | tr " " "-"
	printf "] %d/%d  elapsed %s  ETA %s  %s" \
		"$progress" "$total" "$elapsed_str" "$eta_str"
}

# Header
echo "n,wr,w,half,tv0,tv1,time0,time1" >"$OUTPUT_FILE"

# Create parameter list and run benchmarks sequentially
i=1
start_time=$(date +%s)
progress_bar 0 $total ""
for n in "${n_list[@]}"; do
	for wr in "${wr_list[@]}"; do
		for h in "${half[@]}"; do
			python3 "$SCRIPT_DIR/one.py" \
				-n "$n" \
				-wr "$wr" \
				--half "$h" \
				>>"$OUTPUT_FILE"

			progress_bar $i $total
			i=$((i + 1))
		done
	done
done

echo ""
log_success "Raw results saved."
