#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=scripts/config.sh
source "${ROOT}/scripts/config.sh"
# shellcheck source=scripts/banner.sh
source "${ROOT}/scripts/banner.sh"

resolve_model_dir

# On DGX/RTX Spark (compute capability 12.1), default the launcher to Track B prefill
# (MXFP8 cuBLASLt dense GEMMs + QMMA.SF MoE, ~22% faster prefill on GB10). The engine and
# CLI defaults stay strict Track A; set both flags to 0 to force strict Track A here too.
if [[ -z "${NC_DENSE_PREFILL_MX8+x}" && -z "${NC_MOE_PREFILL_QMMA+x}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  _nc_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  if [[ "${_nc_cap}" == "12.1" ]]; then
    export NC_DENSE_PREFILL_MX8=15
    export NC_MOE_PREFILL_QMMA=1
  fi
fi

USE_SYSTEMD=0
if command -v systemd-run >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
  USE_SYSTEMD=1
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
if [[ "${MTP_STEPS}" -gt 0 && "${SKIP_PCA}" != "1" && -f "${PCA_SIDECAR}" ]]; then
  ENGINE_ARGS+=(--pca-sidecar "${PCA_SIDECAR}")
fi

HTTP_ARGS=(
  --socket "${SOCK_PATH}"
  --model-dir "${MODEL_DIR}"
  --model-name "${MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --workers "${HTTP_WORKERS}"
)

ENV_VARS=(
  NC_USE_PCA_DRAFT NC_PCA_K NC_PCA_MAX_B NC_USE_BLOCK_VERIFY NC_STOCHASTIC_COPY
  NC_MTP_CACHE_ONLY NC_USE_BATCHED_SMQA NC_DRAFT_TEMP_SCALE NC_DRAFT_MIN_P
  NC_DRAFT_TEMP_D0 NC_DRAFT_TEMP_D1 NC_DRAFT_TEMP_D2
  NC_DRAFT_MINP_D0 NC_DRAFT_MINP_D1 NC_DRAFT_MINP_D2
  NC_ALLOC_V2 NC_ALLOC_V3 NC_HIER_COPY NC_STOP_GATE_PMAX
  NC_PREFILL_BF16_SHADOW NC_SKIP_MXFP4_DRAFT_HEAD
  NC_DENSE_PREFILL_MX8 NC_DENSE_PREFILL_FUSE
  NC_MOE_PREFILL_V2 NC_MOE_PREFILL_QMMA
  NC_GDP_WY_SCAN NC_GDP_WY_PREP NC_GDP_WY_MACRO16
  NC_GDP_WY_IO NC_GDP_WY_INV NC_GDP_WY_UBAR NC_GDP_WY_MACRO NC_GDP_WY_PERSIST NC_GDP_WY_FUSE_CONV
  NC_MOE_QMMA_EPI NC_MOE_TC_COMPACT NC_MOE_COHORT_ROWS NC_MOE_PERSIST_L2 NC_MOE_W2_BN
  NC_DSA_PERSIST NC_DSA_NATIVE_FP8 NC_DECODE_DSA_WIDE NC_DECODE_ATTN_SPLITK NC_VISION_TC
  NC_KV_PAGED NC_KV_POOL_PAGES NC_PREFIX_GLOBAL_LRU NC_ALLOW_K0 NC_FORCE_K0
  NC_MTP_CACHE_ONLY_GRAPH NC_ASYNC_IPC NC_STEP_PROFILE
  NC_DENSE_BF16_TC NC_MXFP8_TC_V2 NC_MXFP8_REBASE NC_MXFP8_BN
  NC_PACKED_PREFILL NC_PACKED_MAX_ROWS NC_PACKED_MAX_LANE_LEN NC_PACKED_MAX_CAUSAL_PAIRS NC_PACKED_COALESCE_MS
  NC_MAX_VERIFY_ROWS NC_PARTIAL_SPEC_BUCKETS NC_PARTIAL_SPEC_MAX_B NC_SMQA_INT4
  NC_PREFILL_CURSOR NC_PREFILL_QUANTUM_MS NC_PREFILL_MIXED_CHUNK NC_PREFILL_CURSOR_MIN_LEN NC_VISION_CURSOR NC_ADMISSION_CREDIT_PCT
  NC_W2_KMAJOR NC_DSA_SHARED_PREFIX NC_DSA_DENSE_BQ4 NC_STREAM_PRIO
  NC_PV_TELEMETRY NC_TRUNK_GRAPH NC_MTP_GRAPH NC_ALLOC_R_BASE NC_ALLOC_R_EXTRA
)

HTTP_ENV_VARS=(
  API_KEY NC_API_KEY NC_ALLOW_LOCAL_IMAGES NC_ALLOW_REMOTE_IMAGES NC_MAX_BODY_BYTES NC_MAX_IMAGE_BYTES
  MAX_SEQ_LEN MAX_SLOTS
  TF_PARK_BOOT TF_PARK_TOKEN TF_PARK_HOLDER TF_PARK_NODES TF_PARK_PEERS TF_PARK_AUTO TF_TP_SIZE
  TP_SIZE TP_WORKER TP_MASTER_ADDR TP_MASTER_PORT TP_BACKEND TP_IB_DEVS TP_GID_INDEX TP_WORKER_ROOT TP_WORKER_MODEL_DIR
  RUN_DIR ENGINE_TIMEOUT NC_ENGINE_CMD_JSON NC_ENGINE_LOG
)

archive_previous_logs() {
  local has_logs=0 f
  for f in "${RUN_DIR}/engine.log" "${RUN_DIR}/http.log"; do
    [[ -s "${f}" ]] && has_logs=1
  done
  if (( has_logs == 0 )); then
    return 0
  fi
  local ts dest
  ts="$(date -u +%Y%m%dT%H%M%SZ)-$$"
  dest="${LOG_ARCHIVE_DIR}/run-${ts}"
  mkdir -p "${dest}"
  for f in engine.log http.log; do
    if [[ -s "${RUN_DIR}/${f}" ]]; then
      mv "${RUN_DIR}/${f}" "${dest}/${f}"
    fi
  done
  ln -sfn "${dest}" "${LOG_ARCHIVE_DIR}/latest"
  echo "[start] Archived previous logs to ${dest}"
}

run_smoke_test() {
  local hurl="$1"
  if [[ "${SMOKE_TEST}" != "1" ]] || ! command -v curl >/dev/null 2>&1; then
    return 0
  fi
  local payload
  payload="$("${PY_BIN}" -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": "Reply with OK"}], "max_tokens": 8, "temperature": 0}))' "${MODEL_NAME}")"
  local auth_hdr=()
  local tok="${API_KEY:-${NC_API_KEY:-}}"
  if [[ -n "${tok}" ]]; then
    auth_hdr=(-H "Authorization: Bearer ${tok}")
  fi
  local t0 t1 resp
  t0="$("${PY_BIN}" -c 'import time; print(time.monotonic_ns() // 1_000_000)')"
  if ! resp="$(curl -fsS --max-time "${SMOKE_TIMEOUT}" \
      -H 'Content-Type: application/json' \
      "${auth_hdr[@]}" \
      -d "${payload}" \
      "${hurl}/v1/chat/completions" 2>&1)"; then
    echo "[WARN] Smoke test failed (${hurl}/v1/chat/completions): ${resp}" >&2
    return 1
  fi
  t1="$("${PY_BIN}" -c 'import time; print(time.monotonic_ns() // 1_000_000)')"
  local summary
  summary="$(printf '%s' "${resp}" | "${PY_BIN}" -c '
import json, sys
d = json.load(sys.stdin)
msg = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
msg = " ".join(msg.split())[:60]
toks = (d.get("usage") or {}).get("completion_tokens", "?")
print(f"tokens={toks} reply={msg!r}")
' 2>/dev/null || echo "ok")"
  echo "[start] Smoke test passed in $((t1 - t0)) ms (${summary})"
}

LAN_IP="$(primary_lan_addr)"
HEALTH_HOST="$(health_host)"
HEALTH_URL="http://${HEALTH_HOST}:${PORT}"

if [[ "${DRY_RUN}" == "1" ]]; then
  print_banner 1
  echo "[dry-run] Plan (no changes made):"
  echo "  MODEL_DIR       = ${MODEL_DIR} (${MODEL_DIR_SOURCE})"
  echo "  MODEL_COMPLETE  = $(model_dir_complete "${MODEL_DIR}" && echo yes || echo no-would-download)"
  echo "  PCA_SIDECAR     = ${PCA_SIDECAR} ($([[ -f "${PCA_SIDECAR}" ]] && echo present || echo missing))"
  echo "  QUANT           = gdp=${GDP_QUANT} trunk=${TRUNK_QUANT} lm_head=${LM_HEAD_QUANT} mtp=${MTP_STEPS}"
  echo "  CAPACITY        = max_seq_len=${MAX_SEQ_LEN} slots=${MAX_SLOTS} kv_pool_pages=${NC_KV_POOL_PAGES:-16384(default)}"
  echo "  SUPERVISOR      = $([[ "${USE_SYSTEMD}" == "1" ]] && echo 'systemd-run --user' || echo 'setsid + pidfiles')"
  echo "  TIMEOUTS        = engine=${ENGINE_TIMEOUT}s http=${HTTP_TIMEOUT}s smoke=${SMOKE_TEST}(${SMOKE_TIMEOUT}s)"
  echo "  LISTEN          = http://${HOST}:${PORT} (LAN: http://${LAN_IP}:${PORT}, workers=${HTTP_WORKERS})"
  echo "  LOCK_FILE       = ${LOCK_FILE}"
  echo "  LOGS            = ${RUN_DIR}/{engine,http}.log (archive -> ${LOG_ARCHIVE_DIR}/run-*)"
  echo "  TP_MODE         = tp_size=${TP_SIZE}${TP_WORKER:+ worker=${TP_WORKER} master=${TP_MASTER_ADDR}:${TP_MASTER_PORT} backend=${TP_BACKEND}}"
  echo "  ENGINE_CMD      = ${ROOT}/build/nemochonk_engine ${ENGINE_ARGS[*]}"
  echo "  HTTP_CMD        = ${PY_BIN} ${ROOT}/server/http_server.py ${HTTP_ARGS[*]}"
  for var in "${ENV_VARS[@]}"; do
    if [[ -n "${!var:-}" ]]; then
      echo "  ENV             = ${var}=${!var}"
    fi
  done
  echo "[dry-run] DRY_RUN=1 — nothing stopped, built, or started."
  exit 0
fi

mkdir -p "${RUN_DIR}"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "[ERROR] Another start/stop is already in progress (lock: ${LOCK_FILE})." >&2
  exit 1
fi

print_banner

if [[ "${MODEL_DIR_SOURCE}" == "hf-cache" ]]; then
  echo "[start] Using Hugging Face cached model: ${MODEL_DIR}"
fi

archive_previous_logs
NC_HOLDING_LOCK=1 "${ROOT}/scripts/stop.sh" >/dev/null 2>&1 || true

if [[ ! -x "${ROOT}/build/nemochonk_engine" ]]; then
  echo "[start] Building nemochonk_engine (SM120 + SM121 fatbin with native Pixtral Vision)..."
  make -C "${ROOT}" -j"$(nproc)"
fi

if ! model_dir_complete "${MODEL_DIR}"; then
  echo "[start] Model directory not found or incomplete: ${MODEL_DIR}"
  echo "[start] Downloading ${HF_REPO_ID} via scripts/download_model.sh..."
  "${ROOT}/scripts/download_model.sh" "${MODEL_DIR}"
  if ! model_dir_complete "${MODEL_DIR}"; then
    echo "[ERROR] Model download did not produce a complete checkpoint in: ${MODEL_DIR}"
    exit 1
  fi
fi

if [[ "${MTP_STEPS}" -gt 0 && ! -f "${PCA_SIDECAR}" && "${SKIP_PCA}" != "1" ]]; then
  echo "[start] Building PCA-256 draft LM head sidecar (~66.5 MiB)..."
  "${PY_BIN}" "${ROOT}/scripts/build_pca_head.py" --model-dir "${MODEL_DIR}" --out "${PCA_SIDECAR}" --rank 256
  if [[ -f "${PCA_SIDECAR}" ]]; then
    ENGINE_ARGS+=(--pca-sidecar "${PCA_SIDECAR}")
  fi
fi

if [[ "${TF_PARK_BOOT:-0}" != "1" ]]; then
  # shellcheck source=scripts/park-peers.sh
  source "${ROOT}/scripts/park-peers.sh"
  park_peers
fi

if [[ "${TP_SIZE}" == "2" ]]; then
  if [[ -z "${TP_WORKER}" ]]; then
    echo "[ERROR] TP_SIZE=2 requires TP_WORKER (e.g. TP_WORKER=fd@10.100.1.102)" >&2
    exit 1
  fi
  _wroot="${TP_WORKER_ROOT:-${ROOT}}"
  echo "[start] Syncing nemochonk_engine binary to worker ${TP_WORKER}:${_wroot}/build/..."
  ssh -o BatchMode=yes -o ConnectTimeout=10 "${TP_WORKER}" "mkdir -p $(printf '%q' "${_wroot}/build")"
  scp -q "${ROOT}/build/nemochonk_engine" "${TP_WORKER}:${_wroot}/build/nemochonk_engine"
  NC_ENGINE_CMD_JSON="$("${PY_BIN}" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' \
    "${ROOT}/scripts/tp_engine_wrapper.sh" "${ENGINE_ARGS[@]}")"
else
  NC_ENGINE_CMD_JSON="$("${PY_BIN}" -c 'import json,sys; print(json.dumps(sys.argv[1:]))' \
    "${ROOT}/build/nemochonk_engine" "${ENGINE_ARGS[@]}")"
fi
export NC_ENGINE_CMD_JSON
export NC_ENGINE_LOG="${RUN_DIR}/engine.log"
export TF_TP_SIZE="${TP_SIZE}"

echo "[start] Launching park-supervised OpenAI multimodal server + nemochonk_engine on http://${HOST}:${PORT} (tp=${TP_SIZE}, gdp=${GDP_QUANT}, trunk=${TRUNK_QUANT}, lm_head=${LM_HEAD_QUANT}, mtp=${MTP_STEPS}, ctx=${MAX_SEQ_LEN}, slots=${MAX_SLOTS}, park_boot=${TF_PARK_BOOT:-0})..."
rm -f "${SOCK_PATH}"

if ! "${PY_BIN}" -c "import mistral_common" >/dev/null 2>&1; then
  echo "[WARN] mistral_common not found in ${PY_BIN}; run ./scripts/setup_wsl.sh for the official Tekken v15 tokenizer." >&2
elif ! "${PY_BIN}" -c "import cv2" >/dev/null 2>&1; then
  echo "[WARN] opencv (cv2) not found in ${PY_BIN}; multimodal image requests will fail with 500. Install mistral-common[opencv] (or run ./scripts/setup_wsl.sh)." >&2
fi

if [[ "${USE_SYSTEMD}" == "1" ]]; then
  HTTP_ENV_ARGS=()
  for var in "${ENV_VARS[@]}" "${HTTP_ENV_VARS[@]}"; do
    if [[ -n "${!var:-}" ]]; then
      HTTP_ENV_ARGS+=(--setenv="${var}=${!var}")
    fi
  done
  systemd-run --user --unit=nemochonk-http --collect \
    "${HTTP_ENV_ARGS[@]}" \
    --property="StandardOutput=file:${RUN_DIR}/http.log" \
    --property="StandardError=file:${RUN_DIR}/http.log" \
    "${PY_BIN}" "${ROOT}/server/http_server.py" \
    "${HTTP_ARGS[@]}" 9>&-
else
  setsid "${PY_BIN}" "${ROOT}/server/http_server.py" \
    "${HTTP_ARGS[@]}" \
    >"${RUN_DIR}/http.log" 2>&1 </dev/null 9>&- &
  echo $! > "${RUN_DIR}/http.pid"
fi

if command -v curl >/dev/null 2>&1; then
  READY=0
  TOTAL_WAIT=$(( ENGINE_TIMEOUT + HTTP_TIMEOUT ))
  for _ in $(seq 1 "${TOTAL_WAIT}"); do
    if curl -fsS --max-time 2 "${HEALTH_URL}/health" >/dev/null 2>&1; then
      READY=1
      break
    fi
    if [[ "${USE_SYSTEMD}" == "1" ]]; then
      if ! systemctl --user is-active --quiet nemochonk-http; then
        echo "[ERROR] HTTP/park unit exited early. Logs:"
        tail -n 40 "${RUN_DIR}/http.log" "${RUN_DIR}/engine.log" 2>/dev/null || true
        exit 1
      fi
    elif [[ -f "${RUN_DIR}/http.pid" ]] && ! kill -0 "$(cat "${RUN_DIR}/http.pid")" 2>/dev/null; then
      echo "[ERROR] HTTP/park server exited early. Logs:"
      tail -n 40 "${RUN_DIR}/http.log" "${RUN_DIR}/engine.log" 2>/dev/null || true
      exit 1
    fi
    sleep 1
  done
  if [[ "${READY}" != "1" ]]; then
    echo "[ERROR] Server did not become healthy on ${HEALTH_URL}/health. Logs:"
    tail -n 40 "${RUN_DIR}/http.log" "${RUN_DIR}/engine.log" 2>/dev/null || true
    exit 1
  fi
else
  sleep 2
fi

if [[ "${TF_PARK_BOOT:-0}" != "1" ]]; then
  run_smoke_test "${HEALTH_URL}" || true
fi

echo "[start] Ready on http://${HOST}:${PORT} (LAN: http://${LAN_IP}:${PORT})"
echo "[start] Logs: ${RUN_DIR}/engine.log and ${RUN_DIR}/http.log"
echo "[start] park token: ${TF_PARK_TOKEN}"
