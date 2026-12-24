#!/usr/bin/env bash
# Container entrypoint: runs nemochonk_engine + http_server.py in the foreground.
#   serve     (default) start engine, wait for its socket, start HTTP server, supervise both
#   download  fetch weights into MODEL_DIR via scripts/download_model.sh
#   <other>   exec it (e.g. bash)
set -euo pipefail

ROOT="${ROOT:-/opt/nemochonk}"
# shellcheck source=scripts/config.sh
source "${ROOT}/scripts/config.sh"
resolve_model_dir

log() { echo "[entrypoint] $*"; }

# An arbitrary --user UID may have no passwd entry or home: keep HOME/caches writable.
[[ -n "${HOME:-}" && -w "${HOME}" ]] || export HOME=/tmp
mkdir -p "${RUN_DIR}" 2>/dev/null || true

cmd="${1:-serve}"
case "${cmd}" in
  download)
    exec "${ROOT}/scripts/download_model.sh" "${MODEL_DIR}"
    ;;
  serve) ;;
  *)
    exec "$@"
    ;;
esac

if ! model_dir_complete "${MODEL_DIR}"; then
  if [[ "${AUTO_DOWNLOAD:-0}" == "1" ]]; then
    log "model missing at ${MODEL_DIR}; AUTO_DOWNLOAD=1, downloading (~59 GiB)"
    "${ROOT}/scripts/download_model.sh" "${MODEL_DIR}"
  fi
  if ! model_dir_complete "${MODEL_DIR}"; then
    log "ERROR: model weights missing or incomplete at ${MODEL_DIR}"
    log "  download first:  ./docker/start.sh download"
    log "  or set AUTO_DOWNLOAD=1, or point MODEL_DIR at a complete checkpoint"
    exit 2
  fi
fi

ENGINE_ARGS=(
  --model-dir "${MODEL_DIR}"
  --gdp-quant "${GDP_QUANT}"
  --trunk-quant "${TRUNK_QUANT}"
  --lm-head-quant "${LM_HEAD_QUANT}"
  --max-seq-len "${MAX_SEQ_LEN}"
  --slots "${MAX_SLOTS}"
  --mtp "${MTP_STEPS}"
  --serve-socket "${SOCK_PATH}"
)
if [[ "${MTP_STEPS}" -gt 0 && "${SKIP_PCA}" != "1" ]]; then
  if [[ ! -f "${PCA_SIDECAR}" ]]; then
    log "building PCA-256 draft head sidecar -> ${PCA_SIDECAR}"
    "${PY_BIN}" "${ROOT}/scripts/build_pca_head.py" --model-dir "${MODEL_DIR}" --out "${PCA_SIDECAR}" --rank 256 \
      || log "WARN: PCA sidecar build failed; continuing without it"
  fi
  [[ -f "${PCA_SIDECAR}" ]] && ENGINE_ARGS+=(--pca-sidecar "${PCA_SIDECAR}")
fi

SHM_NAME="$("${PY_BIN}" -c 'import ctypes,sys
l=ctypes.CDLL(sys.argv[1]); b=ctypes.create_string_buffer(128)
l.nc_shm_ring_name_from_sock(sys.argv[2].encode(), b, 128); print(b.value.decode())' \
  "${ROOT}/build/libnc_shm.so" "${SOCK_PATH}" 2>/dev/null || true)"
[[ "${SHM_NAME}" == /nc_imgring_* ]] || SHM_NAME=""

engine_pid=""
http_pid=""
cleaning=0
cleanup() {
  local rc="${1:-0}"
  (( cleaning )) && return
  cleaning=1
  trap - TERM INT
  log "stopping (rc=${rc})"
  for p in "${http_pid}" "${engine_pid}"; do
    [[ -n "${p}" ]] && kill -TERM "${p}" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    local alive=0
    for p in "${http_pid}" "${engine_pid}"; do
      [[ -n "${p}" ]] && kill -0 "${p}" 2>/dev/null && alive=1
    done
    (( alive )) || break
    sleep 0.5
  done
  for p in "${http_pid}" "${engine_pid}"; do
    [[ -n "${p}" ]] && kill -KILL "${p}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  rm -f "${SOCK_PATH}" 2>/dev/null || true
  # exact ring name only: with --ipc=host this /dev/shm is the host's
  if [[ -n "${SHM_NAME}" ]]; then rm -f "/dev/shm${SHM_NAME}" 2>/dev/null || true; fi
  exit "${rc}"
}
trap 'cleanup 143' TERM
trap 'cleanup 130' INT

if [[ -z "${NC_DENSE_PREFILL_MX8+x}" && -z "${NC_MOE_PREFILL_QMMA+x}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  _nc_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  if [[ "${_nc_cap}" == "12.1" ]]; then
    export NC_DENSE_PREFILL_MX8=15
    export NC_MOE_PREFILL_QMMA=1
  fi
fi

rm -f "${SOCK_PATH}"
if ! "${PY_BIN}" -c "import mistral_common" >/dev/null 2>&1; then
  log "WARN: mistral_common not found in ${PY_BIN}; using pure-Python tokenizer fallback"
elif ! "${PY_BIN}" -c "import cv2" >/dev/null 2>&1; then
  log "WARN: opencv (cv2) not found in ${PY_BIN}; multimodal image requests will fail with 500 (rebuild image with mistral-common[opencv])"
fi

NC_ENGINE_CMD_JSON="$("${PY_BIN}" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' \
  "${ROOT}/build/nemochonk_engine" "${ENGINE_ARGS[@]}")"
export NC_ENGINE_CMD_JSON

log "engine: gdp=${GDP_QUANT} trunk=${TRUNK_QUANT} lm_head=${LM_HEAD_QUANT} mtp=${MTP_STEPS} ctx=${MAX_SEQ_LEN} slots=${MAX_SLOTS} model=${MODEL_DIR} park_boot=${TF_PARK_BOOT:-0}"
log "http: ${HOST}:${PORT} workers=${HTTP_WORKERS} (park-supervised)"
exec "${PY_BIN}" "${ROOT}/server/http_server.py" \
  --socket "${SOCK_PATH}" --model-dir "${MODEL_DIR}" --model-name "${MODEL_NAME}" \
  --host "${HOST}" --port "${PORT}" --workers "${HTTP_WORKERS}"
