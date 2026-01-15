#!/bin/bash

set -euo pipefail

# ============================================================================
# Slurm Combinatorial Attack Metrics Runner
# ============================================================================
# This script runs the corresponding combinatorial LWE attack application with
# various parameters and collects metrics for analysis into a SLURM
# environment.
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
# Help message
# ----------------------------------------------------------------------------

show_help() {
	echo -e "
  ${BOLD}Usage:${NC} $(basename "$0") ${YELLOW}<algorithm>${NC} [OPTIONS]

  ${BOLD}Description:${NC}
      Prepare build and submit SLURM batch jobs for the specified combinatorial LWE attack algorithm.
      Automatically compiles the project with release-optimized preset before job submission.

  ${BOLD}Arguments:${NC}
      ${CYAN}<algorithm>${NC}                      Algorithm name: ${YELLOW}odlyzko${NC}, ${YELLOW}howgrave_graham${NC}, or ${YELLOW}meet-lwe${NC}

  ${BOLD}Options:${NC}
      ${CYAN}--seed${NC} ${YELLOW}<value>${NC}                    Seed for RNG reproducibility (optional, passed to all jobs)
      ${CYAN}--debug${NC}                           Enable debug logging
      ${CYAN}-h, --help${NC}                       Show this help message

  ${BOLD}Examples:${NC}
      $(basename "$0") odlyzko
      $(basename "$0") howgrave_graham --debug
      $(basename "$0") meet-lwe --seed 12345
  "
}

# ----------------------------------------------------------------------------
# Parse and validate command line arguments
# ----------------------------------------------------------------------------

parse_arguments() {
	if [[ $# -eq 0 ]]; then
		log_error "Algorithm name is required"
		show_help
		exit 1
	fi

	ALGORITHM=""
	SEED=""
	DEBUG=0

	while [[ $# -gt 0 ]]; do
		case "$1" in
		-h | --help)
			show_help
			exit 0
			;;
		--seed)
			if [[ -z "${2:-}" ]]; then
				log_error "Argument for --seed is missing"
				exit 1
			fi
			SEED="$2"
			shift 2
			;;
		--debug)
			DEBUG=1
			shift
			;;
		*)
			if [[ -z "$ALGORITHM" ]]; then
				ALGORITHM="$1"
				shift
			else
				log_error "Unexpected argument: $1"
				show_help
				exit 1
			fi
			;;
		esac
	done

	if [[ -z "$ALGORITHM" ]]; then
		log_error "Algorithm name is required"
		show_help
		exit 1
	fi
}

validate_arguments() {
	log_section "Validating Arguments"

	case "$ALGORITHM" in
	odlyzko | howgrave_graham | meet-lwe)
		log_debug "Algorithm: $ALGORITHM"
		;;
	*)
		log_error "Unknown algorithm: $ALGORITHM"
		log_error "Supported algorithms: odlyzko, howgrave_graham, meet-lwe"
		exit 1
		;;
	esac

	if [[ -n "$SEED" ]]; then
		log_debug "Seed: $SEED"
	else
		log_debug "Seed: Auto-generated per job"
	fi

	log_success "Arguments validated successfully"
}

# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------

build_seed_args() {
	if [[ -n "$SEED" ]]; then
		echo "--seed $SEED"
	else
		echo ""
	fi
}

submit_job() {
	local cmd="$*"
	log_debug "Running: $cmd"

	if eval "$cmd"; then
		log_success "Job submitted successfully"
		return 0
	else
		log_error "Failed to submit job"
		return 1
	fi
}

prepare_build() {
	log_section "Preparing Build"

	log_info "Setting up Spack environment..."
	if {
		source ~/spack/share/spack/setup-env.sh
		spack load time gcc@15.2.0 cmake@4.1.2
	}; then
		log_success "Spack environment set up successfully"
	else
		log_error "Failed to set up Spack environment"
		exit 1
	fi

	log_info "Configuring CMake with release-optimized preset..."
	if cmake --preset=release-optimized \
		-DCMAKE_C_COMPILER="$(which gcc)" \
		-DCMAKE_CXX_COMPILER="$(which g++)"; then
		log_success "CMake configuration completed"
	else
		log_error "CMake configuration failed"
		exit 1
	fi

	log_info "Building project..."
	if cmake --build "build/release" -j"$(nproc)"; then
		log_success "Build completed"
	else
		log_error "Build failed"
		exit 1
	fi
}

# ----------------------------------------------------------------------------
# Run SLURM batch job(s)
# ----------------------------------------------------------------------------

run_batch_jobs() {
	log_section "Submitting SLURM Batch Job(s)"

	local script_name="${ALGORITHM}_metrics.sh"
	local script_path="utils/${script_name}"

	if [[ ! -f "$script_path" ]]; then
		log_error "Metrics script not found: $script_path"
		exit 1
	fi

	log_info "Script: $script_path"

	if [[ "$ALGORITHM" == "odlyzko" ]]; then
		log_info "Submitting Odlyzko (unbalanced) job..."
		submit_job sbatch --job-name="O-U-N-N" "$script_path" \
			--instances_root "../instances/" \
			--odlyzko_bin "build/release/apps/odlyzko" \
			--metric_path "metrics/results/serafin/odlyzko-unbalanced.txt" \
			$(build_seed_args)

		log_info "Submitting Odlyzko (balanced) job..."
		submit_job sbatch --job-name="O-B-N-N" "$script_path" \
			--instances_root "../instances/" \
			--odlyzko_bin "build/release/apps/odlyzko" \
			--metric_path "metrics/results/serafin/odlyzko-balanced.txt" \
			--balanced \
			$(build_seed_args)

		log_info "Submitting Odlyzko (unbalanced, filter 0.05) job..."
		submit_job sbatch --job-name="O-U-0.05-N" "$script_path" \
			--instances_root "../instances/" \
			--odlyzko_bin "build/release/apps/odlyzko" \
			--metric_path "metrics/results/serafin/odlyzko-unbalanced-filter_05.txt" \
			--filter_probability 0.05 \
			$(build_seed_args)

		log_info "Submitting Odlyzko (balanced, filter 0.05) job..."
		submit_job sbatch --job-name="O-B-0.05-N" "$script_path" \
			--instances_root "../instances/" \
			--odlyzko_bin "build/release/apps/odlyzko" \
			--metric_path "metrics/results/serafin/odlyzko-balanced-filter_05.txt" \
			--balanced \
			--filter_probability 0.05 \
			$(build_seed_args)

		log_info "Submitting Odlyzko (unbalanced, collision 0.5) job..."
		submit_job sbatch --job-name="O-U-N-0.5" "$script_path" \
			--instances_root "../instances/" \
			--odlyzko_bin "build/release/apps/odlyzko" \
			--metric_path "metrics/results/serafin/odlyzko-unbalanced-collision_5.txt" \
			--collision_probability 0.5 \
			$(build_seed_args)

		log_info "Submitting Odlyzko (balanced, collision 0.5) job..."
		submit_job sbatch --job-name="O-B-N-0.5" "$script_path" \
			--instances_root "../instances/" \
			--odlyzko_bin "build/release/apps/odlyzko" \
			--metric_path "metrics/results/serafin/odlyzko-balanced-collision_5.txt" \
			--balanced \
			--collision_probability 0.5 \
			$(build_seed_args)

		log_info "Submitting Odlyzko (unbalanced, filter 0.05, collision 0.5) job..."
		submit_job sbatch --job-name="O-U-0.05-0.5" "$script_path" \
			--instances_root "../instances/" \
			--odlyzko_bin "build/release/apps/odlyzko" \
			--metric_path "metrics/results/serafin/odlyzko-unbalanced-filter_05-collision_5.txt" \
			--filter_probability 0.05 \
			--collision_probability 0.5 \
			$(build_seed_args)

		log_info "Submitting Odlyzko (balanced, filter 0.05, collision 0.5) job..."
		submit_job sbatch --job-name="O-B-0.05-0.5" "$script_path" \
			--instances_root "../instances/" \
			--odlyzko_bin "build/release/apps/odlyzko" \
			--metric_path "metrics/results/serafin/odlyzko-balanced-filter_05-collision_5.txt" \
			--balanced \
			--filter_probability 0.05 \
			--collision_probability 0.5 \
			$(build_seed_args)

	elif [[ "$ALGORITHM" == "howgrave_graham" ]]; then
		log_info "Submitting Howgrave Graham (unbalanced) job..."
		log_info "Submitting Howgrave Graham (unbalanced, collision 0.5) job..."
		submit_job sbatch --job-name="HG-U-0.5" "$script_path" \
			--instances_root "../instances/" \
			--howgrave_graham_bin "build/release/apps/howgrave_graham" \
			--metric_path "metrics/results/serafin/howgrave_graham-unbalanced-collision_5.txt" \
			--collision_probability 0.5 \
			$(build_seed_args)

		log_info "Submitting Howgrave Graham (balanced, collision 0.5) job..."
		submit_job sbatch --job-name="HG-B-0.5" "$script_path" \
			--instances_root "../instances/" \
			--howgrave_graham_bin "build/release/apps/howgrave_graham" \
			--metric_path "metrics/results/serafin/howgrave_graham-balanced-collision_5.txt" \
			--balanced \
			--collision_probability 0.5 \
			$(build_seed_args)

	elif [[ "$ALGORITHM" == "meet-lwe" ]]; then
		log_info "Submitting Meet-LWE (unbalanced, collision 0.5) job..."
		submit_job sbatch --job-name="ML-U-N-0.5" "$script_path" \
			--instances_root "../instances/" \
			--meet_lwe_bin "build/release/apps/meet_lwe" \
			--metric_path "metrics/results/serafin/meet_lwe-unbalanced-collision_5.txt" \
			--collision_probability 0.5 \
			$(build_seed_args)

		log_info "Submitting Meet-LWE (balanced, collision 0.5) job..."
		submit_job sbatch --job-name="ML-B-N-0.5" "$script_path" \
			--instances_root "../instances/" \
			--meet_lwe_bin "build/release/apps/meet_lwe" \
			--metric_path "metrics/results/serafin/meet_lwe-balanced-collision_5.txt" \
			--balanced \
			--collision_probability 0.5 \
			$(build_seed_args)

		log_info "Submitting Meet-LWE (unbalanced, filter 0.05, collision 0.5) job..."
		submit_job sbatch --job-name="ML-U-0.05-0.5" "$script_path" \
			--instances_root "../instances/" \
			--meet_lwe_bin "build/release/apps/meet_lwe" \
			--metric_path "metrics/results/serafin/meet_lwe-unbalanced-filter_05-collision_5.txt" \
			--filter_probability 0.05 \
			--collision_probability 0.5 \
			$(build_seed_args)

		log_info "Submitting Meet-LWE (balanced, filter 0.05, collision 0.5) job..."
		submit_job sbatch --job-name="ML-B-0.05-0.5" "$script_path" \
			--instances_root "../instances/" \
			--meet_lwe_bin "build/release/apps/meet_lwe" \
			--metric_path "metrics/results/serafin/meet_lwe-balanced-filter_05-collision_5.txt" \
			--balanced \
			--filter_probability 0.05 \
			--collision_probability 0.5 \
			$(build_seed_args)
	fi
}

# ----------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------

main() {
	log_section "SLURM Combinatorial Attack Metrics Runner"

	parse_arguments "$@"
	validate_arguments
	prepare_build
	run_batch_jobs

	log_section "Done"
	log_success "Job submission completed!"
}

main "$@"
