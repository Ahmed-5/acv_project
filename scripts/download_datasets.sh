#!/usr/bin/env bash
# =============================================================================
# DoGDepthNet — dataset acquisition
# =============================================================================
#   bash scripts/download_datasets.sh --list
#   bash scripts/download_datasets.sh nyu_h5 diode_val
#   bash scripts/download_datasets.sh --all-core
#   bash scripts/download_datasets.sh --status
#
# Everything lands in $ACV_DATA (see env.sh). Downloads are resumable: re-run
# the same command after an interruption and it continues where it stopped.
# Each dataset writes a .done marker after successful extraction, so re-running
# a completed dataset is a no-op.
# =============================================================================
set -Eeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f "$REPO_DIR/env.sh" ]] && source "$REPO_DIR/env.sh"
DATA_ROOT="${ACV_DATA:-$REPO_DIR/datasets}"
DL_CACHE="$DATA_ROOT/_downloads"
mkdir -p "$DATA_ROOT" "$DL_CACHE"

if [[ -t 1 ]]; then
  C_OK=$'\033[32m'; C_WARN=$'\033[33m'; C_HDR=$'\033[1;36m'; C_DIM=$'\033[2m'; C_OFF=$'\033[0m'
else C_OK=; C_WARN=; C_HDR=; C_DIM=; C_OFF=; fi
log()  { printf '%s[data]%s %s\n' "$C_DIM" "$C_OFF" "$*"; }
ok()   { printf '%s  ✓%s %s\n' "$C_OK" "$C_OFF" "$*"; }
warn() { printf '%s  !%s %s\n' "$C_WARN" "$C_OFF" "$*"; }
die()  { printf '\033[31m  ✗\033[0m %s\n' "$*" >&2; exit 1; }

# ── Registry ─────────────────────────────────────────────────────────────────
# key | role | approx GB | one-line description
declare -A DS_ROLE DS_SIZE DS_DESC
reg() { DS_ROLE[$1]=$2; DS_SIZE[$1]=$3; DS_DESC[$1]=$4; }

reg nyu_h5          "indoor train+test"   33   "NYU Depth V2, DenseDepth/FastDepth H5 split (~47k train / 654 Eigen test)"
reg nyu_labeled     "indoor test"          2.8 "NYU Depth V2 official labeled .mat (1449 densely-labeled frames)"
reg vkitti2         "outdoor train+test"  15   "Virtual KITTI 2 — synthetic driving, perfect dense depth + edges"
reg kitti_selection "outdoor test"         1.9 "KITTI depth-prediction val_selection_cropped (1000 self-contained RGB+GT)"
reg kitti_annotated "outdoor train"       13   "KITTI dense annotated depth maps (needs KITTI raw RGB separately)"
reg diode_val       "cross-domain test"    2.6 "DIODE val — indoor AND outdoor from one FARO scanner (matched sensor)"
reg diode_train     "cross-domain train"  81   "DIODE train split (large)"
reg sunrgbd         "indoor test"          6.4 "SUN RGB-D — 10335 frames, 4 sensors (zero-shot indoor)"
reg ibims1          "indoor boundary test" 0.4 "iBims-1 — 100 laser-scanned frames with annotated depth boundaries (MANUAL)"
reg hypersim        "indoor synth train" 120  "Hypersim — 77k photorealistic indoor imgs with EXACT rendered depth; fills the sharp-GT indoor cell (subset)"
reg ddad            "outdoor train"      256  "DDAD — 75900 real driving frames, dense LiDAR (single 256 GB tar)"

CORE=(nyu_h5 vkitti2 kitti_selection diode_val)

# ── Args ─────────────────────────────────────────────────────────────────────
WANT=()
case "${1:-}" in
  ""|-h|--help) sed -n '2,15p' "$0"; echo; printf '%s\n' "Datasets:"; ;;
  --list)   ;;
  --status) ;;
  --all-core) WANT=("${CORE[@]}") ;;
  *) WANT=("$@") ;;
esac

show_table() {
  printf '\n%s%-17s %-21s %7s  %s%s\n' "$C_HDR" "KEY" "ROLE" "SIZE" "DESCRIPTION" "$C_OFF"
  # iterate the registry itself so a newly registered dataset cannot be
  # silently missing from --list
  for k in nyu_h5 nyu_labeled vkitti2 kitti_selection kitti_annotated \
           diode_val diode_train sunrgbd ibims1 hypersim ddad; do
    local mark="  "
    [[ -f "$DATA_ROOT/$k/.done" ]] && mark="${C_OK}✓ ${C_OFF}"
    printf '%s%-17s %-21s %6s G  %s\n' "$mark" "$k" "${DS_ROLE[$k]}" "${DS_SIZE[$k]}" "${DS_DESC[$k]}"
  done
  printf '\n  core set (--all-core): %s\n' "${CORE[*]}"
  printf '  data root            : %s\n\n' "$DATA_ROOT"
}

if [[ "${1:-}" == "--list" || "${1:-}" == "" || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  show_table; exit 0
fi
if [[ "${1:-}" == "--status" ]]; then
  show_table
  df -h "$DATA_ROOT" | tail -1 | awk '{printf "  disk: %s used of %s (%s free)\n", $3, $2, $4}'
  du -sh "$DATA_ROOT"/*/ 2>/dev/null | sed 's/^/  /'
  exit 0
fi

# ── Helpers ──────────────────────────────────────────────────────────────────
fetch() {  # fetch <url> <dest>  — resumable, retries, progress
  local url="$1" dest="$2"
  if [[ -f "$dest.complete" ]]; then log "cached $(basename "$dest")"; return 0; fi
  log "GET $(basename "$dest")"
  curl -fL --retry 8 --retry-delay 5 --retry-all-errors -C - \
       --connect-timeout 30 -o "$dest" "$url"
  touch "$dest.complete"
}

need_python() { "${ACV_ROOT:+$ACV_ROOT/venv/bin/python}" -c '' 2>/dev/null && echo "$ACV_ROOT/venv/bin/python" || echo python3; }

# ── Per-dataset recipes ──────────────────────────────────────────────────────
get_nyu_h5() {
  local out="$DATA_ROOT/nyu_depth_v2"
  mkdir -p "$out"
  local PY; PY="$(need_python)"
  log "downloading sayakpaul/nyu_depth_v2 shards from HuggingFace (~33 GB)"
  "$PY" - "$out" <<'PY'
import os, sys
from huggingface_hub import snapshot_download
out = sys.argv[1]
p = snapshot_download(repo_id="sayakpaul/nyu_depth_v2", repo_type="dataset",
                      local_dir=os.path.join(out, "_hf"),
                      allow_patterns=["data/*.tar", "README.md"],
                      max_workers=8)
print("snapshot at", p)
PY
  log "extracting webdataset shards -> $out/{train,val}"
  for split in train val; do
    mkdir -p "$out/$split"
    for tarball in "$out"/_hf/data/${split}-*.tar; do
      [[ -e "$tarball" ]] || continue
      local stamp="$out/$split/.extracted_$(basename "$tarball")"
      [[ -f "$stamp" ]] && continue
      log "  tar -x $(basename "$tarball")"
      tar -xf "$tarball" -C "$out/$split"
      touch "$stamp"
    done
  done
  # NOTE: no `find ... | head` here -- under `set -o pipefail` the early pipe
  # close makes find exit 141 and takes the whole script down silently.
  local n_train n_val
  n_train=$(find "$out/train" -name '*.h5' -printf . | wc -c)
  n_val=$(find "$out/val" -name '*.h5' -printf . | wc -c)
  [[ "$n_train" -gt 0 ]] || die "extraction produced no train .h5 files"
  ok "nyu_h5: train=$n_train val=$n_val h5 files"
  mkdir -p "$DATA_ROOT/nyu_h5"
  ln -sfn "$out" "$DATA_ROOT/nyu_h5/root"
  touch "$out/.done" "$DATA_ROOT/nyu_h5/.done"
}

get_nyu_labeled() {
  local out="$DATA_ROOT/nyu_labeled"; mkdir -p "$out"
  fetch "http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat" \
        "$out/nyu_depth_v2_labeled.mat"
  fetch "http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat" "$out/splits.mat" || true
  touch "$out/.done"; ok "nyu_labeled ready"
}

get_vkitti2() {
  local out="$DATA_ROOT/vkitti2"; mkdir -p "$out"
  local base="https://download.europe.naverlabs.com/virtual_kitti_2.0.3"
  fetch "$base/vkitti_2.0.3_rgb.tar"   "$DL_CACHE/vkitti_rgb.tar"
  fetch "$base/vkitti_2.0.3_depth.tar" "$DL_CACHE/vkitti_depth.tar"
  for t in rgb depth; do
    [[ -f "$out/.extracted_$t" ]] && continue
    log "extracting vkitti $t"
    tar -xf "$DL_CACHE/vkitti_$t.tar" -C "$out"
    touch "$out/.extracted_$t"
  done
  touch "$out/.done"; ok "vkitti2 ready ($(find "$out" -name '*.png' | wc -l) pngs)"
}

get_kitti_selection() {
  local out="$DATA_ROOT/kitti_selection"; mkdir -p "$out"
  fetch "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_selection.zip" \
        "$DL_CACHE/data_depth_selection.zip"
  [[ -f "$out/.extracted" ]] || { unzip -qo "$DL_CACHE/data_depth_selection.zip" -d "$out"; touch "$out/.extracted"; }
  touch "$out/.done"; ok "kitti_selection ready"
}

get_kitti_annotated() {
  local out="$DATA_ROOT/kitti_annotated"; mkdir -p "$out"
  fetch "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_annotated.zip" \
        "$DL_CACHE/data_depth_annotated.zip"
  [[ -f "$out/.extracted" ]] || { unzip -qo "$DL_CACHE/data_depth_annotated.zip" -d "$out"; touch "$out/.extracted"; }
  touch "$out/.done"
  warn "kitti_annotated holds GT only — pair it with KITTI raw RGB (~175 GB, scripts/kitti_raw_list.txt)"
}

get_diode() {  # $1 = val | train
  local split="$1" out="$DATA_ROOT/diode_$1"; mkdir -p "$out"
  fetch "http://diode-dataset.s3.amazonaws.com/${split}.tar.gz" "$DL_CACHE/diode_${split}.tar.gz"
  [[ -f "$out/.extracted" ]] || { log "extracting diode $split"; tar -xzf "$DL_CACHE/diode_${split}.tar.gz" -C "$out"; touch "$out/.extracted"; }
  touch "$out/.done"
  ok "diode_$split ready (indoor=$(find "$out" -path '*indoors*' -name '*.png' | wc -l) outdoor=$(find "$out" -path '*outdoor*' -name '*.png' | wc -l))"
}

get_sunrgbd() {
  local out="$DATA_ROOT/sunrgbd"; mkdir -p "$out"
  fetch "https://rgbd.cs.princeton.edu/data/SUNRGBD.zip" "$DL_CACHE/SUNRGBD.zip"
  [[ -f "$out/.extracted" ]] || { unzip -qo "$DL_CACHE/SUNRGBD.zip" -d "$out"; touch "$out/.extracted"; }
  touch "$out/.done"; ok "sunrgbd ready"
}

get_ibims1() {
  cat <<'EOF'
  iBims-1 requires a (free) registration, so it cannot be scripted.

    1. Request access:  https://www.asg.ed.tum.de/lmf/ibims1/
    2. Unpack the archive so that it looks like:
         $ACV_DATA/ibims1/
           rgb/*.png  depth/*.png  edges/*.png  mask_invalid/*.png  mask_transp/*.png
           imagelist.txt
    3. Re-run:  bash scripts/download_datasets.sh --status

  iBims-1 is the only public benchmark with *manually annotated* depth
  discontinuities, which is what makes its DBE metric the reference measure
  for edge bleeding. The ablation runner falls back to GT-derived edges on
  other datasets when iBims-1 is absent.
EOF
}

get_ddad() {
  local out="$DATA_ROOT/ddad"; mkdir -p "$out"
  fetch "https://tri-ml-public.s3.amazonaws.com/github/DDAD/datasets/DDAD.tar" "$DL_CACHE/DDAD.tar"
  [[ -f "$out/.extracted" ]] || { log "extracting DDAD (256 GB)"; tar -xf "$DL_CACHE/DDAD.tar" -C "$out"; touch "$out/.extracted"; }
  touch "$out/.done"; ok "ddad ready"
}

get_hypersim() {
  # Full Hypersim is ~950 GB across 461 per-scene zips. HYPERSIM_SCENES scenes
  # is a useful training set at a fraction of that. Scene ids are ai_VVV_NNN
  # and are walked in order, so the subset is deterministic and resumable.
  local out="$DATA_ROOT/hypersim"; mkdir -p "$out"
  local want="${HYPERSIM_SCENES:-60}"
  local base="https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes"
  log "fetching $want Hypersim scenes (~2 GB each) -> $out"
  local got=0 vol nn id
  # Scene ids are ai_VVV_NNN with THREE-digit zero padding on both fields.
  for vol in $(seq 1 55); do
    for nn in $(seq 1 10); do
      [[ $got -ge $want ]] && break 2
      id=$(printf 'ai_%03d_%03d' "$vol" "$nn")
      if [[ -f "$out/$id/.done" ]]; then got=$((got+1)); continue; fi
      curl -fsI "$base/$id.zip" >/dev/null 2>&1 || continue
      fetch "$base/$id.zip" "$DL_CACHE/$id.zip" || continue
      # Keep only tonemapped RGB and geometry depth; the other render passes
      # are most of the archive and are unused here.
      unzip -qo "$DL_CACHE/$id.zip" -d "$out" '*final_preview*' '*geometry_hdf5*' 2>/dev/null \
        || unzip -qo "$DL_CACHE/$id.zip" -d "$out" 2>/dev/null || true
      rm -f "$DL_CACHE/$id.zip" "$DL_CACHE/$id.zip.complete"
      mkdir -p "$out/$id"; touch "$out/$id/.done"; got=$((got+1))
      ok "  $id  ($got/$want)"
    done
  done
  touch "$out/.done"
  ok "hypersim: $got scenes, $(find "$out" -name '*.hdf5' -printf . | wc -c) depth files"
  warn "Hypersim stores DISTANCE-to-camera, not planar depth -- convert with the focal length"
}

# ── Dispatch ─────────────────────────────────────────────────────────────────
for key in "${WANT[@]}"; do
  [[ -n "${DS_ROLE[$key]:-}" ]] || die "unknown dataset '$key' (try --list)"
  if [[ -f "$DATA_ROOT/$key/.done" || -f "$DATA_ROOT/${key/nyu_h5/nyu_depth_v2}/.done" ]]; then
    ok "$key already complete — skipping"; continue
  fi
  printf '\n%s── %s (%s, ~%s GB) %s\n' "$C_HDR" "$key" "${DS_ROLE[$key]}" "${DS_SIZE[$key]}" "$C_OFF"
  case "$key" in
    nyu_h5)          get_nyu_h5 ;;
    nyu_labeled)     get_nyu_labeled ;;
    vkitti2)         get_vkitti2 ;;
    kitti_selection) get_kitti_selection ;;
    kitti_annotated) get_kitti_annotated ;;
    diode_val)       get_diode val ;;
    diode_train)     get_diode train ;;
    sunrgbd)         get_sunrgbd ;;
    ibims1)          get_ibims1 ;;
    hypersim)        get_hypersim ;;
    ddad)            get_ddad ;;
  esac
done

printf '\n'; ok "done"
df -h "$DATA_ROOT" | tail -1 | awk '{printf "  disk: %s free\n", $4}'
