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
# Generate parameter list and run in parallel
# ---------------------------------------------------------

log_info "Using 1 CPU core to benchmark Integer Operation runtimes"
log_info "Saving results to: $OUTPUT_FILE"

log_info "Running benchmarks..."

# Run benchmark file
python3 "$SCRIPT_DIR/one.py" --filename "$FILENAME" --seed "$SEED"

log_success "Raw results saved."
