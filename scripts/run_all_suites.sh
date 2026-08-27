#!/usr/bin/env bash
# =============================================================================
# Run the whole ablation programme, in priority order.
# =============================================================================
#   bash scripts/run_all_suites.sh                 # everything, resumable
#   bash scripts/run_all_suites.sh --gpus 0        # single GPU
#   bash scripts/run_all_suites.sh --only backbones dog_design
#   bash scripts/run_all_suites.sh --dry-run
#
# Every suite is invoked with --resume, so this script is safe to kill and
# restart: finished runs are skipped and only the remainder is executed.
# Suites whose datasets are missing are skipped with a message rather than
# taking the whole programme down.
# =============================================================================
set -Eeuo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
[[ -f env.sh ]] && source env.sh

GPUS="${GPUS:-0,1}"
JOBS_PER_GPU="${JOBS_PER_GPU:-4}"
DRY=""
ONLY=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift ;;
    --jobs-per-gpu) JOBS_PER_GPU="$2"; shift ;;
    --dry-run) DRY="--dry-run" ;;
    --only) shift; while [[ $# -gt 0 && "$1" != --* ]]; do ONLY+=("$1"); shift; done; continue ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown arg $1" >&2; exit 1 ;;
  esac
  shift
done

# Priority order: the studies the paper cannot do without come first, so an
# interrupted programme still yields a complete story.
SUITES=(
  losses_powerset_indoor      # A1  124  headline: every loss subset, indoor
  output_resolution           # E    24  is the x2 upsample the real cause of bleeding?
  dog_design                  # C    45  the paper's own contribution
  boundary_stack              # F    16  do the two boundary levers compose?
  dog_repair                  # G    18  can the DoG mechanism be repaired?
  multiarch_power             # I    90  3 encoders x 5 seeds: the powered replication
  multiarch_full              # J    54  same design at 50 epochs: budget-invariance
  backbones                   # B    36  does DoG survive a change of encoder?
  domain                      # D    12  indoor vs outdoor transfer
  losses_degenerate           # A3    4  the no-GT subsets, documented
  losses_weight_control       # A4   24  loss-scale confound control
  loss_ratio                  # A5    7  is the collapse a weight-RATIO effect?
  losses_powerset_outdoor     # A2  124  every loss subset, outdoor
)

if [[ ${#ONLY[@]} -gt 0 ]]; then SUITES=("${ONLY[@]}"); fi

# Datasets each suite needs; a suite is skipped if any is absent.
needs_nyu="losses_powerset_indoor output_resolution dog_design boundary_stack dog_repair multiarch_power multiarch_full gt_sharpness backbones losses_degenerate losses_weight_control loss_ratio domain"
needs_vkitti="losses_powerset_outdoor domain"

have() { [[ -d "${ACV_DATA:-datasets}/$1" ]] && [[ -n "$(ls -A "${ACV_DATA:-datasets}/$1" 2>/dev/null)" ]]; }

printf '\n\033[1;36m═══ ablation programme ═══\033[0m\n'
printf '  gpus %s x %s jobs   runs root %s\n\n' "$GPUS" "$JOBS_PER_GPU" "${ACV_RUNS:-ablation_runs}"

START=$(date +%s)
for s in "${SUITES[@]}"; do
  f="ablations/suites/$s.yaml"
  [[ -f "$f" ]] || { echo "  ! no such suite: $f"; continue; }

  if [[ " $needs_nyu " == *" $s "* ]] && ! have nyu_depth_v2; then
    echo "  ~ skipping $s (NYU not downloaded)"; continue
  fi
  if [[ " $needs_vkitti " == *" $s "* ]] && ! have vkitti2; then
    echo "  ~ skipping $s (Virtual KITTI 2 not downloaded)"; continue
  fi

  printf '\n\033[1;36m── %s ──\033[0m %s\n' "$s" "$(date -u +%H:%M:%S)"
  t0=$(date +%s)
  python -u -m ablations.run_ablation --suite "$f" \
      --gpus "$GPUS" --jobs-per-gpu "$JOBS_PER_GPU" --resume $DRY \
    || echo "  ! $s exited non-zero; continuing with the next suite"
  printf '  %s took %s min\n' "$s" "$(( ($(date +%s) - t0) / 60 ))"

  # Analyse as we go, so a partially finished programme is still reportable.
  res="${ACV_RUNS:-ablation_runs}/$s/results.jsonl"
  if [[ -z "$DRY" && -f "$res" ]]; then
    python -m ablations.analyze --results "$res" --latex --plots --limit 20 \
        > "${ACV_RUNS:-ablation_runs}/$s/analysis.txt" 2>&1 \
      || echo "  ! analysis failed for $s"
    echo "  analysis -> ${ACV_RUNS:-ablation_runs}/$s/analysis/"
  fi
done

printf '\n\033[32mprogramme finished in %s min\033[0m\n' "$(( ($(date +%s) - START) / 60 ))"
