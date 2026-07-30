#!/usr/bin/env bash
# =============================================================================
# DoGDepthNet — one-shot environment bootstrap
# =============================================================================
# Creates a self-contained Python environment plus a workspace for datasets,
# caches and experiment outputs, then verifies the install end-to-end.
#
#   bash scripts/setup_env.sh                 # full setup (venv + deps + check)
#   bash scripts/setup_env.sh --check-only    # only run the verification report
#   bash scripts/setup_env.sh --cpu           # CPU-only torch wheels
#   bash scripts/setup_env.sh --cuda cu121    # pin a different CUDA wheel index
#   bash scripts/setup_env.sh --force         # delete and rebuild the venv
#
# Everything heavy (venv, wheels, HF cache, torch hub cache, datasets,
# checkpoints, run logs) is placed under $ACV_ROOT, which defaults to the
# largest writable mount, so the OS disk is never filled.
#
# After it finishes, activate with:   source env.sh
# =============================================================================
set -Eeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# ── Pretty logging ───────────────────────────────────────────────────────────
if [[ -t 1 ]]; then
  C_OK=$'\033[32m'; C_WARN=$'\033[33m'; C_ERR=$'\033[31m'
  C_HDR=$'\033[1;36m'; C_DIM=$'\033[2m'; C_OFF=$'\033[0m'
else
  C_OK=; C_WARN=; C_ERR=; C_HDR=; C_DIM=; C_OFF=
fi
log()  { printf '%s[setup]%s %s\n' "$C_DIM" "$C_OFF" "$*"; }
ok()   { printf '%s  ✓%s %s\n' "$C_OK" "$C_OFF" "$*"; }
warn() { printf '%s  !%s %s\n' "$C_WARN" "$C_OFF" "$*"; }
die()  { printf '%s  ✗%s %s\n' "$C_ERR" "$C_OFF" "$*" >&2; exit 1; }
hdr()  { printf '\n%s── %s %s\n' "$C_HDR" "$*" "$C_OFF"; }
trap 'die "failed at line $LINENO: ${BASH_COMMAND}"' ERR

# ── Arguments ────────────────────────────────────────────────────────────────
CHECK_ONLY=0
FORCE=0
CUDA_TAG="auto"          # auto | cpu | cu118 | cu121 | cu124 | cu126
PY_BIN="${PY_BIN:-}"
SKIP_OPTIONAL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only)    CHECK_ONLY=1 ;;
    --force)         FORCE=1 ;;
    --cpu)           CUDA_TAG="cpu" ;;
    --cuda)          CUDA_TAG="${2:?--cuda needs a tag like cu124}"; shift ;;
    --python)        PY_BIN="${2:?--python needs an interpreter}"; shift ;;
    --torch-version) TORCH_VERSION="${2:?--torch-version needs a version}"; shift ;;
    --no-optional)   SKIP_OPTIONAL=1 ;;
    -h|--help)       sed -n '2,20p' "$0"; exit 0 ;;
    *)               die "unknown argument: $1" ;;
  esac
  shift
done

# ── 1. Pick the workspace root ───────────────────────────────────────────────
hdr "1/8  Workspace"

pick_workspace_root() {
  if [[ -n "${ACV_ROOT:-}" ]]; then echo "$ACV_ROOT"; return; fi
  # Largest writable mount with >= 50 GB free wins; otherwise fall back to $HOME.
  local best="" best_avail=0 mp avail
  while read -r avail mp; do
    [[ -d "$mp" ]] || continue
    [[ "$mp" =~ ^/(proc|sys|dev|run|boot|snap|var/snap) ]] && continue
    # writable directly, or we hold passwordless sudo to create a subdir
    if [[ -w "$mp" ]] || sudo -n true 2>/dev/null; then
      if (( avail > best_avail )); then best_avail=$avail; best="$mp"; fi
    fi
  done < <(df -Pk -x tmpfs -x devtmpfs -x squashfs -x overlay 2>/dev/null \
             | awk 'NR>1 && $4 ~ /^[0-9]+$/ {print $4, $6}')
  if [[ -n "$best" && $best_avail -gt 52428800 ]]; then
    [[ "$best" == "/" ]] && echo "/opt/acv" || echo "${best%/}/acv"
  else
    echo "$HOME/acv_workspace"
  fi
}

ACV_ROOT="$(pick_workspace_root)"
if [[ ! -d "$ACV_ROOT" ]]; then
  mkdir -p "$ACV_ROOT" 2>/dev/null || {
    sudo -n mkdir -p "$ACV_ROOT" && sudo -n chown "$(id -u):$(id -g)" "$ACV_ROOT"
  }
fi
[[ -w "$ACV_ROOT" ]] || die "workspace root $ACV_ROOT is not writable"

mkdir -p "$ACV_ROOT"/{data,checkpoints,runs,caches/{hf,torch,pip,timm}}
AVAIL_GB=$(df -Pk "$ACV_ROOT" | awk 'NR==2{printf "%.0f", $4/1048576}')
ok "workspace  : $ACV_ROOT  (${AVAIL_GB} GB free)"
ok "repository : $REPO_DIR"

VENV_DIR="$ACV_ROOT/venv"

# ── 2. Host inventory ────────────────────────────────────────────────────────
hdr "2/8  Host"

OS_NAME="$(uname -s)"; ARCH="$(uname -m)"
ok "os/arch    : $OS_NAME $ARCH  ($(nproc) cores, $(free -g 2>/dev/null | awk 'NR==2{print $2}' || echo '?') GB RAM)"

DRIVER_CUDA=""
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  N_GPU=$(nvidia-smi -L | wc -l)
  DRIVER_CUDA=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9]\+\.[0-9]\+\).*/\1/p' | head -1)
  ok "gpus       : $N_GPU × $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  (driver CUDA $DRIVER_CUDA)"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/               /'
else
  N_GPU=0
  warn "no NVIDIA GPU visible — falling back to CPU wheels"
  CUDA_TAG="cpu"
fi

# Map driver CUDA -> the newest PyTorch wheel index it can run.
if [[ "$CUDA_TAG" == "auto" ]]; then
  major="${DRIVER_CUDA%%.*}"; minor="${DRIVER_CUDA##*.}"
  if   [[ -z "$DRIVER_CUDA" ]];                       then CUDA_TAG="cpu"
  elif (( major > 12 || (major == 12 && minor >= 6) )); then CUDA_TAG="cu126"
  elif (( major == 12 && minor >= 4 ));                 then CUDA_TAG="cu124"
  elif (( major == 12 ));                               then CUDA_TAG="cu121"
  else                                                       CUDA_TAG="cu118"
  fi
fi
ok "wheel index: $CUDA_TAG"

# ── 3. Python interpreter ────────────────────────────────────────────────────
hdr "3/8  Python"

if [[ -z "$PY_BIN" ]]; then
  for cand in python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then PY_BIN="$(command -v "$cand")"; break; fi
  done
fi
[[ -n "$PY_BIN" ]] || die "no python3 interpreter found"

PY_VER="$("$PY_BIN" -c 'import sys;print("%d.%d"%sys.version_info[:2])')"
case "$PY_VER" in
  3.10|3.11|3.12) ok "interpreter: $PY_BIN (python $PY_VER)" ;;
  *) warn "python $PY_VER is outside the tested 3.10–3.12 range; continuing anyway" ;;
esac

if ! "$PY_BIN" -c 'import venv' >/dev/null 2>&1; then
  warn "python venv module missing — attempting apt install"
  sudo -n apt-get update -qq && sudo -n apt-get install -y -qq "python${PY_VER}-venv" \
    || die "install python${PY_VER}-venv and re-run"
fi

# ── 4. Virtual environment ───────────────────────────────────────────────────
hdr "4/8  Virtual environment"

if [[ $FORCE -eq 1 && -d "$VENV_DIR" ]]; then
  log "removing existing venv (--force)"; rm -rf "$VENV_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  [[ $CHECK_ONLY -eq 1 ]] && die "no venv at $VENV_DIR and --check-only was given"
  log "creating venv at $VENV_DIR"
  "$PY_BIN" -m venv "$VENV_DIR"
fi
ok "venv       : $VENV_DIR"

VPY="$VENV_DIR/bin/python"
export PIP_CACHE_DIR="$ACV_ROOT/caches/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1

# ── 5. Dependencies ──────────────────────────────────────────────────────────
hdr "5/8  Dependencies"

if [[ $CHECK_ONLY -eq 0 ]]; then
  log "upgrading pip toolchain"
  "$VPY" -m pip install -q --upgrade pip setuptools wheel

  if [[ "$CUDA_TAG" == "cpu" ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
  else
    TORCH_INDEX="https://download.pytorch.org/whl/$CUDA_TAG"
  fi

  # Wheel availability differs per CUDA index and changes over time, so we ask
  # pip for a compatible torch/torchvision pair rather than hard-pinning a
  # version that may not exist for this index. The exact resolved versions are
  # frozen into requirements-lock.txt below, which is what makes runs
  # reproducible.
  log "installing pytorch from $TORCH_INDEX  (several minutes)"
  if [[ -n "${TORCH_VERSION:-}" ]]; then
    "$VPY" -m pip install -q --index-url "$TORCH_INDEX" \
        "torch==${TORCH_VERSION}" torchvision \
      || die "torch==${TORCH_VERSION} is not available on $TORCH_INDEX"
  else
    "$VPY" -m pip install -q --index-url "$TORCH_INDEX" torch torchvision \
      || die "could not install torch from $TORCH_INDEX"
  fi

  log "installing project requirements"
  "$VPY" -m pip install -q -r "$REPO_DIR/requirements-ablation.txt"

  if [[ $SKIP_OPTIONAL -eq 0 ]]; then
    log "installing optional extras (logging / plotting / dev)"
    "$VPY" -m pip install -q \
        tensorboard wandb seaborn "pytest>=8" || warn "optional extras failed (non-fatal)"
  fi

  # Freeze exactly what landed, so a reviewer can reproduce this environment
  # bit-for-bit even after upstream indices move on.
  "$VPY" -m pip freeze > "$REPO_DIR/requirements-lock.txt"
  {
    printf '# Resolved on %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '# host: %s %s | python %s | wheel index: %s\n' "$OS_NAME" "$ARCH" "$PY_VER" "$CUDA_TAG"
    printf '# regenerate with: bash scripts/setup_env.sh --force\n'
    cat "$REPO_DIR/requirements-lock.txt"
  } > "$REPO_DIR/requirements-lock.txt.tmp" && mv "$REPO_DIR/requirements-lock.txt.tmp" "$REPO_DIR/requirements-lock.txt"
  ok "dependencies installed (froze $(grep -c '==' "$REPO_DIR/requirements-lock.txt") packages to requirements-lock.txt)"
else
  ok "skipped (--check-only)"
fi

# ── 6. Repo activation file ──────────────────────────────────────────────────
hdr "6/8  Activation file"

cat > "$REPO_DIR/env.sh" <<EOF
# Auto-generated by scripts/setup_env.sh on $(date -u +%Y-%m-%dT%H:%M:%SZ)
# Usage:  source env.sh
export ACV_ROOT="$ACV_ROOT"
export ACV_REPO="$REPO_DIR"
export ACV_DATA="\$ACV_ROOT/data"
export ACV_CKPT="\$ACV_ROOT/checkpoints"
export ACV_RUNS="\$ACV_ROOT/runs"

# Keep every cache off the OS disk.
export HF_HOME="\$ACV_ROOT/caches/hf"
export HUGGINGFACE_HUB_CACHE="\$ACV_ROOT/caches/hf/hub"
export TORCH_HOME="\$ACV_ROOT/caches/torch"
export TIMM_HOME="\$ACV_ROOT/caches/timm"
export PIP_CACHE_DIR="\$ACV_ROOT/caches/pip"
export XDG_CACHE_HOME="\$ACV_ROOT/caches"

# Determinism / reproducibility knobs used by the ablation runner.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false
# OMP threads: leave room for dataloader workers on many-core hosts.
export OMP_NUM_THREADS=\${OMP_NUM_THREADS:-8}

export PYTHONPATH="\$ACV_REPO\${PYTHONPATH:+:\$PYTHONPATH}"
source "$VENV_DIR/bin/activate"
EOF
ok "wrote $REPO_DIR/env.sh"

# ── 7. Directory scaffolding ─────────────────────────────────────────────────
hdr "7/8  Scaffolding"
mkdir -p "$REPO_DIR"/{checkpoints,results,logs}
for link in data_ws checkpoints_ws runs_ws; do :; done
# Convenience symlinks from the repo into the workspace (git-ignored).
ln -sfn "$ACV_ROOT/data"        "$REPO_DIR/datasets"
ln -sfn "$ACV_ROOT/runs"        "$REPO_DIR/ablation_runs"
ok "repo dirs + symlinks ready (datasets -> \$ACV_DATA, ablation_runs -> \$ACV_RUNS)"

# ── 8. Verification ──────────────────────────────────────────────────────────
hdr "8/8  Verification"

"$VPY" - <<'PYCHECK'
import importlib, os, sys, textwrap

def line(name, value, good=True):
    mark = "\033[32m  ✓\033[0m" if good else "\033[33m  !\033[0m"
    print(f"{mark} {name:<12}: {value}")

print(f"\033[2m[setup]\033[0m python executable {sys.executable}")

try:
    import torch
except Exception as e:                                   # pragma: no cover
    print(f"\033[31m  ✗\033[0m torch import failed: {e}")
    sys.exit(1)

line("torch", torch.__version__)
line("cuda build", torch.version.cuda or "cpu-only", torch.version.cuda is not None)
line("cuda avail", torch.cuda.is_available(), torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        line(f"  gpu{i}", f"{p.name}  {p.total_memory/2**30:.0f} GiB  sm_{p.major}{p.minor}")
    # tiny matmul + autocast smoke test on every visible device
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i), torch.autocast("cuda", dtype=torch.bfloat16):
            a = torch.randn(512, 512, device=f"cuda:{i}")
            _ = (a @ a).float().sum().item()
    line("gpu matmul", "bf16 autocast OK")

for mod, attr in [("torchvision", "__version__"), ("timm", "__version__"),
                  ("numpy", "__version__"), ("h5py", "__version__"),
                  ("cv2", "__version__"), ("scipy", "__version__"),
                  ("PIL", "__version__"), ("pandas", "__version__"),
                  ("matplotlib", "__version__"), ("yaml", "__version__"),
                  ("tqdm", "__version__"), ("datasets", "__version__"),
                  ("huggingface_hub", "__version__")]:
    try:
        m = importlib.import_module(mod)
        line(mod, getattr(m, attr, "?"))
    except Exception as e:
        line(mod, f"MISSING ({type(e).__name__})", False)

# Repo import smoke test.
sys.path.insert(0, os.environ.get("ACV_REPO", os.getcwd()))
for mod in ["models.dog_depth_net", "losses.dog_losses", "data.nyu_dataset"]:
    try:
        importlib.import_module(mod)
        line(mod.split(".")[-1], "importable")
    except Exception as e:
        line(mod.split(".")[-1], f"import failed: {type(e).__name__}: {e}", False)

# Forward/backward on the actual network.
try:
    import torch
    from models.dog_depth_net import DoGDepthNet
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = DoGDepthNet(pretrained=False).to(dev)
    x = torch.randn(2, 3, 128, 160, device=dev)
    y = net(x); y.mean().backward()
    line("DoGDepthNet", f"forward+backward OK  out={tuple(y.shape)}  params={net.count_params()}")
except Exception as e:
    line("DoGDepthNet", f"FAILED: {type(e).__name__}: {e}", False)
PYCHECK

hdr "Done"
cat <<EOF
  Activate the environment with:

      ${C_HDR}source env.sh${C_OFF}

  Then fetch data and run experiments:

      bash scripts/download_datasets.sh --list
      bash scripts/download_datasets.sh nyu_h5
      python -m ablations.run_ablation --suite ablations/suites/smoke.yaml

EOF
