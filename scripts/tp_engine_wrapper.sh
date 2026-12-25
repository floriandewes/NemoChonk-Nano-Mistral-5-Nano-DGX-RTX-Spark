#!/usr/bin/env bash
# ParkSupervisor engine wrapper for 2x DGX Spark (TP=2 + EP=2).
# Starts Rank 1 on TP_WORKER over SSH and Rank 0 locally, and tears BOTH down
# cleanly on SIGTERM/SIGINT/EXIT so POST /admin/park releases 100% GPU memory on both Sparks.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
TP_WORKER="${TP_WORKER:?TP_WORKER must be set (e.g. fd@10.100.1.102) when TP_SIZE=2}"
TP_MASTER_ADDR="${TP_MASTER_ADDR:?TP_MASTER_ADDR must be set when TP_SIZE=2}"
TP_MASTER_PORT="${TP_MASTER_PORT:-29580}"
TP_BACKEND="${TP_BACKEND:-auto}"
TP_IB_DEVS="${TP_IB_DEVS:-}"
TP_GID_INDEX="${TP_GID_INDEX:--1}"
TP_WORKER_ROOT="${TP_WORKER_ROOT:-${ROOT}}"
TP_WORKER_MODEL_DIR="${TP_WORKER_MODEL_DIR:-}"
RUN_DIR="${RUN_DIR:-${ROOT}/run}"
mkdir -p "${RUN_DIR}"

ENGINE_BIN="${ROOT}/build/nemochonk_engine"
WORKER_BIN="${TP_WORKER_ROOT}/build/nemochonk_engine"
WORKER_LOG="${RUN_DIR}/engine-rank1.log"

# Split forwarded CLI args: Rank 0 gets everything, Rank 1 omits --serve-socket and --pca-sidecar
# and optionally substitutes --model-dir with TP_WORKER_MODEL_DIR.
RANK0_ARGS=("$@")
RANK1_ARGS=()
i=0
while (( i < ${#RANK0_ARGS[@]} )); do
  arg="${RANK0_ARGS[$i]}"
  case "${arg}" in
    --serve-socket|--pca-sidecar)
      i=$((i + 2))
      continue
      ;;
    --model-dir)
      RANK1_ARGS+=(--model-dir)
      if [[ -n "${TP_WORKER_MODEL_DIR}" ]]; then
        RANK1_ARGS+=("${TP_WORKER_MODEL_DIR}")
      else
        RANK1_ARGS+=("${RANK0_ARGS[$((i + 1))]}")
      fi
      i=$((i + 2))
      continue
      ;;
    *)
      RANK1_ARGS+=("${arg}")
      i=$((i + 1))
      ;;
  esac
done

TP_COMMON_ARGS=(
  --tp-size 2
  --tp-master "${TP_MASTER_ADDR}"
  --tp-port "${TP_MASTER_PORT}"
  --tp-backend "${TP_BACKEND}"
  --tp-gid-index "${TP_GID_INDEX}"
)
if [[ -n "${TP_IB_DEVS}" ]]; then
  TP_COMMON_ARGS+=(--tp-ib-devs "${TP_IB_DEVS}")
fi

# Collect NC_* env vars to forward to Rank 1 so Track A/B, KV pool, etc. match Rank 0 1:1.
REMOTE_ENV_CMD="export PATH=/usr/local/cuda/bin:\$PATH LD_LIBRARY_PATH=/usr/local/cuda/lib64\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
while IFS='=' read -r k v; do
  case "${k}" in
    NC_*)
      [[ "${k}" == "NC_ENGINE_CMD_JSON" || "${k}" == "NC_ENGINE_LOG" || "${k}" == "NC_API_KEY" ]] && continue
      REMOTE_ENV_CMD+=" $(printf '%s=%q' "${k}" "${v}")"
      ;;
  esac
done < <(env)

REMOTE_CMD="${REMOTE_ENV_CMD}; exec $(printf '%q' "${WORKER_BIN}")"
for a in "${RANK1_ARGS[@]}" "${TP_COMMON_ARGS[@]}" --tp-rank 1; do
  REMOTE_CMD+=" $(printf '%q' "${a}")"
done

R0_PID=""
R1_SSH_PID=""
CLEANED=0

cleanup() {
  if (( CLEANED )); then return 0; fi
  CLEANED=1
  if [[ -n "${R0_PID}" ]] && kill -0 "${R0_PID}" 2>/dev/null; then
    kill -TERM "${R0_PID}" 2>/dev/null || true
  fi
  if [[ -n "${R1_SSH_PID}" ]] && kill -0 "${R1_SSH_PID}" 2>/dev/null; then
    kill -TERM "${R1_SSH_PID}" 2>/dev/null || true
  fi
  # Ensure remote nemochonk_engine rank 1 terminates immediately and releases 100% GPU RAM
  ssh -o BatchMode=yes -o ConnectTimeout=5 "${TP_WORKER}" \
    "pkill -TERM -f 'nemochonk_engine.*--tp-port ${TP_MASTER_PORT}.*--tp-rank 1' 2>/dev/null || true" \
    </dev/null >/dev/null 2>&1 || true
  sleep 0.5
  if [[ -n "${R0_PID}" ]] && kill -0 "${R0_PID}" 2>/dev/null; then
    kill -KILL "${R0_PID}" 2>/dev/null || true
  fi
  ssh -o BatchMode=yes -o ConnectTimeout=5 "${TP_WORKER}" \
    "pkill -KILL -f 'nemochonk_engine.*--tp-port ${TP_MASTER_PORT}.*--tp-rank 1' 2>/dev/null || true" \
    </dev/null >/dev/null 2>&1 || true
}
trap cleanup SIGTERM SIGINT EXIT

# Pre-clean any stale remote rank-1 worker on the same port
ssh -o BatchMode=yes -o ConnectTimeout=10 "${TP_WORKER}" \
  "pkill -TERM -f 'nemochonk_engine.*--tp-port ${TP_MASTER_PORT}.*--tp-rank 1' 2>/dev/null || true" \
  </dev/null >/dev/null 2>&1 || true

# Start Rank 0 first (listens on TP_MASTER_PORT)
"${ENGINE_BIN}" "${RANK0_ARGS[@]}" "${TP_COMMON_ARGS[@]}" --tp-rank 0 &
R0_PID=$!

# Start Rank 1 over SSH (connects to TP_MASTER_ADDR:TP_MASTER_PORT with retry loop)
ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  "${TP_WORKER}" "bash -lc $(printf '%q' "${REMOTE_CMD}")" \
  </dev/null >"${WORKER_LOG}" 2>&1 &
R1_SSH_PID=$!

# Supervise both processes: if either exits, tear down the other and propagate exit code.
while true; do
  if ! kill -0 "${R0_PID}" 2>/dev/null; then
    wait "${R0_PID}" || rc=$?
    cleanup
    exit "${rc:-0}"
  fi
  if ! kill -0 "${R1_SSH_PID}" 2>/dev/null; then
    wait "${R1_SSH_PID}" || rc=$?
    echo "[tp-wrapper] Rank 1 exited early (rc=${rc:-0}); stopping Rank 0." >&2
    cleanup
    exit "${rc:-1}"
  fi
  sleep 0.5
done
