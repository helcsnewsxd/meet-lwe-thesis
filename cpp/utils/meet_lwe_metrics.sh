#!/bin/bash
#SBATCH --mail-type=ALL
#SBATCH --mail-user=emanuel.nicolas.herrador@unc.edu.ar
#SBATCH --partition=multi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64

set -euo pipefail

# ============================================================================
# Meet-LWE Metrics Runner
# ============================================================================
# This script runs the Meet-LWE attack application with various parameters
# and collects metrics for analysis.
# ============================================================================

# ----------------------------------------------------------------------------
# Pretty logging
# ----------------------------------------------------------------------------

readonly RED='\033[0;31m'
readonly GREEN='\033[0;32m'
readonly YELLOW='\033[1;33m'
readonly BLUE='\033[0;34m'
readonly MAGENTA='\033[0;35m'
readonly CYAN='\033[0;36m'
readonly BOLD='\033[1m'
readonly NC='\033[0m'

log_info() {
	echo -e "${BLUE}${BOLD}[INFO]${NC} $*" >&2
}
log_success() {
	echo -e "${GREEN}${BOLD}[SUCCESS]${NC} $*" >&2
}
log_warning() {
	echo -e "${YELLOW}${BOLD}[WARNING]${NC} $*" >&2
}
log_error() {
	echo -e "${RED}${BOLD}[ERROR]${NC} $*" >&2
}
log_debug() {
	if [[ "${DEBUG:-0}" == "1" ]]; then
		echo -e "${MAGENTA}${BOLD}[DEBUG]${NC} $*" >&2
	fi
}
log_section() {
	echo -e "\n${CYAN}${BOLD}==>${NC} ${BOLD}$*${NC}" >&2
}

# ----------------------------------------------------------------------------
# Default variables
# ----------------------------------------------------------------------------

BALANCED=false
FILTER_PROBABILITY=""
COLLISION_PROBABILITY=""
METRIC_PATH=""
SEED=""
MEET_LWE_BIN="./build/release/apps/meet_lwe"
INSTANCES_ROOT="../instances"
DEBUG=0

TIME=$(which time || echo "/usr/bin/time")

# ----------------------------------------------------------------------------
# Help message
# ----------------------------------------------------------------------------

show_help() {
	echo -e "
  ${BOLD}Usage:${NC} $(basename "$0") [OPTIONS]

  ${BOLD}Description:${NC}
      Run Meet-LWE attack on all test cases with metrics collection and pretty logging.
      The script iterates through all test cases in the instances folder based on the --balanced flag.

  ${BOLD}Optional Arguments:${NC}
      ${CYAN}--metric_path${NC} ${YELLOW}<path>${NC}              Custom name for the metrics output file (obligatory)
      ${CYAN}--balanced${NC}                        Use balanced instances (default: unbalanced)
      ${CYAN}--filter_probability${NC} ${YELLOW}<value>${NC}      Filter probability (0.0 - 1.0)
      ${CYAN}--collision_probability${NC} ${YELLOW}<value>${NC}   Collision probability (0.0 - 1.0) (obligatory)
      ${CYAN}--seed${NC} ${YELLOW}<value>${NC}                    Seed for RNG reproducibility (optional)
      ${CYAN}--meet_lwe_bin${NC} ${YELLOW}<path>${NC}             Path to meet_lwe binary (default: ./build/release/apps/meet_lwe)
      ${CYAN}--instances_root${NC} ${YELLOW}<path>${NC}           Root path to instances folder (default: ../instances)
      ${CYAN}--debug${NC}                           Enable debug logging
      ${CYAN}-h, --help${NC}                        Show this help message

  ${BOLD}Examples:${NC}
      $(basename "$0") --collision_probability 0.5 --metric_path ./metrics/meet_lwe.txt
      $(basename "$0") --collision_probability 0.5 --balanced --metric_path ./metrics/meet_lwe_balanced.txt
      $(basename "$0") --collision_probability 0.5 --filter_probability 0.05 --metric_path ./metrics/meet_lwe_filtered.txt
  "
}

# ----------------------------------------------------------------------------
# Parse and validate command line arguments
# ----------------------------------------------------------------------------

parse_arguments() {
	while [[ $# -gt 0 ]]; do
		case $1 in
		-h | --help)
			show_help
			exit 0
			;;
		--balanced)
			BALANCED=true
			shift
			;;
		--filter_probability)
			if [[ -z "${2:-}" ]]; then
				log_error "Argument for --filter_probability is missing"
				exit 1
			fi
			FILTER_PROBABILITY="$2"
			shift 2
			;;
		--collision_probability)
			if [[ -z "${2:-}" ]]; then
				log_error "Argument for --collision_probability is missing"
				exit 1
			fi
			COLLISION_PROBABILITY="$2"
			shift 2
			;;
		--seed)
			if [[ -z "${2:-}" ]]; then
				log_error "Argument for --seed is missing"
				exit 1
			fi
			SEED="$2"
			shift 2
			;;
		--metric_path)
			if [[ -z "${2:-}" ]]; then
				log_error "Argument for --metric_path is missing"
				exit 1
			fi
			METRIC_PATH="$2"
			shift 2
			;;
		--meet_lwe_bin)
			if [[ -z "${2:-}" ]]; then
				log_error "Argument for --meet_lwe_bin is missing"
				exit 1
			fi
			MEET_LWE_BIN="$2"
			shift 2
			;;
		--instances_root)
			if [[ -z "${2:-}" ]]; then
				log_error "Argument for --instances_root is missing"
				exit 1
			fi
			INSTANCES_ROOT="$2"
			shift 2
			;;
		--debug)
			DEBUG=1
			shift
			;;
		-*)
			log_error "Unknown option: $1"
			echo "Use --help for usage information."
			exit 1
			;;
		*)
			log_error "Unexpected positional argument: $1"
			echo "Use --help for usage information."
			exit 1
			;;
		esac
	done
}

validate_arguments() {
	log_section "Validating Arguments"

	if [[ -n "$METRIC_PATH" ]]; then
		OUTPUT_DIR=$(dirname "$METRIC_PATH")

		if [[ ! -d "$OUTPUT_DIR" ]]; then
			log_error "Output directory for metric path does not exist: $OUTPUT_DIR"
			exit 1
		fi
	else
		log_error "Metric path is required. Please provide it using --metric_path <path>."
		exit 1
	fi

	if [[ ! -d "$INSTANCES_ROOT" ]]; then
		log_error "Instances root directory does not exist: $INSTANCES_ROOT"
		exit 1
	fi
	log_debug "Instances root: $INSTANCES_ROOT"

	if [[ "$BALANCED" == true ]]; then
		INSTANCES_DIR="${INSTANCES_ROOT}/balanced"
	else
		INSTANCES_DIR="${INSTANCES_ROOT}/unbalanced"
	fi

	if [[ ! -d "$INSTANCES_DIR" ]]; then
		log_error "Instances directory does not exist: $INSTANCES_DIR"
		exit 1
	fi
	log_debug "Instances directory: $INSTANCES_DIR"

	if [[ -n "$FILTER_PROBABILITY" ]]; then
		if ! [[ "$FILTER_PROBABILITY" =~ ^[0-9]*\.?[0-9]+$ ]]; then
			log_error "Filter probability must be a number: $FILTER_PROBABILITY"
			exit 1
		fi
		if (($(echo "$FILTER_PROBABILITY < 0.0 || $FILTER_PROBABILITY > 1.0" | bc -l))); then
			log_error "Filter probability must be between 0.0 and 1.0: $FILTER_PROBABILITY"
			exit 1
		fi
		log_debug "Filter probability: $FILTER_PROBABILITY"
	fi

	if ! [[ "$COLLISION_PROBABILITY" =~ ^[0-9]*\.?[0-9]+$ ]]; then
		log_error "Collision probability must be a number: $COLLISION_PROBABILITY"
		exit 1
	fi
	if (($(echo "$COLLISION_PROBABILITY < 0.0 || $COLLISION_PROBABILITY > 1.0" | bc -l))); then
		log_error "Collision probability must be between 0.0 and 1.0: $COLLISION_PROBABILITY"
		exit 1
	fi
	log_debug "Collision probability: $COLLISION_PROBABILITY"

	if [[ ! -f "$MEET_LWE_BIN" ]]; then
		log_error "Meet-LWE binary not found: $MEET_LWE_BIN"
		exit 1
	fi

	log_success "All arguments validated successfully"
}

show_summary() {
	log_section "Summary"

	echo -e "${BOLD}Configuration:${NC}"
	echo -e "  Instances Type:          $([ "$BALANCED" == true ] && echo "Balanced" || echo "Unbalanced")"
	echo -e "  Instances Directory:     $INSTANCES_DIR"
	echo -e "  Collision Probability:   $COLLISION_PROBABILITY"
	[[ -n "$FILTER_PROBABILITY" ]] && echo -e "  Filter Probability:      $FILTER_PROBABILITY"
	echo -e "  Seed:                    $([ -n "$SEED" ] && echo "$SEED" || echo "Auto-generated")"
	echo -e "  Metric File:             $METRIC_PATH"
	echo ""
}

# ----------------------------------------------------------------------------
# Run instances
# ----------------------------------------------------------------------------

extract_n_from_test_case() {
	local test_case_name="$1"
	local n
	n=$(echo "$test_case_name" | grep -oP '^\d+' || echo "")
	n=$((10#$n))
	echo "$n"
}

extract_secret_from_private_file() {
	local private_file="$1"
	local n="$2"
	tail -n "$n" "$private_file" | tr -d '\015' | tr '\n' ' ' | sed 's/ $//'
}

validate_secret_recovery() {
	local stdout_file="$1"
	local private_file="$2"
	local test_case_name="$3"

	local n
	n=$(extract_n_from_test_case "$test_case_name")

	if [[ -z "$n" || "$n" -eq 0 ]]; then
		log_error "Could not extract N from test case name: $test_case_name"
		return 1
	fi

	log_debug "N extracted from test case: $n"

	if ! grep -q "Secret recovered successfully: " "$stdout_file"; then
		log_error "Output does not contain 'Secret recovered successfully:' line"
		return 1
	fi

	local recovered_secret
	recovered_secret=$(grep "Secret recovered successfully: " "$stdout_file" | tr -d '\015' | sed 's/Secret recovered successfully: //' | sed 's/ $//')

	local expected_secret
	expected_secret=$(extract_secret_from_private_file "$private_file" "$n")

	log_debug "Recovered secret: [$recovered_secret]"
	log_debug "Expected secret:  [$expected_secret]"

	if [[ "$recovered_secret" != "$expected_secret" ]]; then
		log_error "Secret mismatch!"
		log_error "  Recovered: $recovered_secret"
		log_error "  Expected:  $expected_secret"
		return 1
	fi

	log_success "Secret validation passed"
	return 0
}

build_command() {
	local instance_path="$1"
	local permutation_path="$2"
	local cmd=("$MEET_LWE_BIN" "$instance_path")

	if [[ "$BALANCED" == true ]]; then
		cmd+=("--balanced")
	fi

	cmd+=("--collision_probability" "$COLLISION_PROBABILITY")

	if [[ -n "$FILTER_PROBABILITY" ]]; then
		cmd+=("--filter_probability" "$FILTER_PROBABILITY")
	fi

	if [[ -n "$SEED" ]]; then
		cmd+=("--seed" "$SEED")
	fi

	# Si tiene permutation path y no es balanced
	if [[ -n "$permutation_path" ]]; then
		cmd+=("--permutation_path" "$permutation_path")
	fi

	cmd+=("--no_background_cleaning")
	cmd+=("--debug")

	echo "${cmd[@]}"
}

run_all_attacks() {
	log_section "Running Meet-LWE Attack on All Test Cases"

	# Get all test case directories
	local test_dirs=()
	while IFS= read -r -d '' dir; do
		test_dirs+=("$dir")
	done < <(find "$INSTANCES_DIR" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)

	local total_cases=${#test_dirs[@]}
	log_info "Found $total_cases test cases in $INSTANCES_DIR"

	if [[ $total_cases -eq 0 ]]; then
		log_warning "No test cases found in $INSTANCES_DIR"
		return
	fi

	local success_count=0
	local failure_count=0
	local case_num=0

	# Initialize metrics file with header
	echo "# Meet-LWE Attack Metrics" >"$METRIC_PATH"
	echo "# Generated on: $(date)" >>"$METRIC_PATH"
	echo "# Instance Type: $([ "$BALANCED" == true ] && echo "Balanced" || echo "Unbalanced")" >>"$METRIC_PATH"
	echo "# Collision Probability: $COLLISION_PROBABILITY" >>"$METRIC_PATH"
	[[ -n "$FILTER_PROBABILITY" ]] && echo "# Filter Probability: $FILTER_PROBABILITY" >>"$METRIC_PATH"
	echo "# Seed: $([ -n "$SEED" ] && echo "$SEED" || echo "Auto-generated")" >>"$METRIC_PATH"
	echo "" >>"$METRIC_PATH"

	# Run attack on each test case
	for test_dir in "${test_dirs[@]}"; do
		case_num=$((case_num + 1))

		local test_name
		test_name=$(basename "$test_dir")

		log_section "Test Case $case_num/$total_cases: $test_name"

		# Check for required files
		local public_file="${test_dir}/0-public.txt"
		local private_file="${test_dir}/0-private.txt"
		local permutation_file="${test_dir}/0-permutation-meetlwe.txt"

		if [[ ! -f "$public_file" ]]; then
			log_error "Public file not found: $public_file"
			failure_count=$((failure_count + 1))
			continue
		fi

		if [[ ! -f "$private_file" ]]; then
			log_error "Private file not found: $private_file"
			failure_count=$((failure_count + 1))
			continue
		fi

		if [[ ! -f "$permutation_file" ]]; then
			log_error "Permutation file not found: $permutation_file (will run without it)"
			failure_count=$((failure_count + 1))
			continue
		fi

		# Build command
		local cmd
		cmd=$(build_command "$public_file" "$permutation_file")
		log_debug "Command: $cmd"

		# Run attack and capture metrics
		log_info "Starting attack execution..."

		# Create temporary files for output
		local stdout_file
		local time_file

		stdout_file=$(mktemp)
		time_file=$(mktemp)

		# Execute with time measurement
		if $TIME -v -o "$time_file" bash -c "$cmd" >"$stdout_file"; then
			log_success "Attack completed successfully"
			local elapsed_time
			elapsed_time=$(grep -m 1 'Elapsed (wall clock) time' "$time_file" | sed 's/^[[:space:]]*//')
			log_info "$elapsed_time"

			# Validate secret recovery
			if validate_secret_recovery "$stdout_file" "$private_file" "$test_name"; then
				# Append results to metrics file
				echo "================================================" >>"$METRIC_PATH"
				echo "Test Case: $test_name" >>"$METRIC_PATH"
				echo "================================================" >>"$METRIC_PATH"
				echo "" >>"$METRIC_PATH"

				# Add stdout output
				echo "--- Standard Output ---" >>"$METRIC_PATH"
				cat "$stdout_file" >>"$METRIC_PATH"
				echo "" >>"$METRIC_PATH"

				# Add time metrics
				echo "--- Time Metrics ---" >>"$METRIC_PATH"
				cat "$time_file" >>"$METRIC_PATH"
				echo "" >>"$METRIC_PATH"

				success_count=$((success_count + 1))
			else
				log_error "Secret validation failed"
				failure_count=$((failure_count + 1))
			fi
		else
			log_error "Attack failed with exit code $?"

			failure_count=$((failure_count + 1))
		fi

		# Clean up temporary files
		rm -f "$stdout_file" "$time_file"
	done

	# Print summary
	log_section "Execution Summary"
	log_info "Total test cases: $total_cases"
	log_success "Successful: $success_count"
	if [[ $failure_count -gt 0 ]]; then
		log_error "Failed: $failure_count"
	else
		log_info "Failed: $failure_count"
	fi

	log_info "Results saved to: $METRIC_PATH"
}

# ----------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------

main() {
	log_section "Meet-LWE Metrics Runner"

	parse_arguments "$@"
	validate_arguments
	show_summary
	run_all_attacks

	log_section "Done"
	log_success "All operations completed successfully!"
}

main "$@"
