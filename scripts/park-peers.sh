#!/usr/bin/env bash
# Park sibling recipes before NemoChonk-Nano loads weights (~81 GiB) on the Spark.
# Compatible with GLM-5.3-Flash, DeepSeek-V4.1-Flash, and Qwen4-35B-FP8 /admin/park API.

park_peers_log()  { printf '[park-peers] %s\n' "$*"; }
park_peers_fail() { printf '[park-peers] ERROR: %s\n' "$*" >&2; exit 1; }

# Only bits 0..1 (Spark ranks) matter; older GLM builds leave bits 2..31 set (4294967292).
park_mask_clear() {
  local raw="${1:-1}"
  [[ "$raw" =~ ^[0-9]+$ ]] || return 1
  (( (raw & 3) == 0 ))
}

park_one_peer() {
  local base="$1" token="$2" nodes_json="$3" holder="$4"
  local auth=() code="" body mask="" attempt
  base="${base%/}"
  [[ -n "$token" ]] && auth=(-H "Authorization: Bearer $token")

  body=$(mktemp)

  code=$(curl -sS -m 5 -o "$body" -w '%{http_code}' "${auth[@]}" "$base/admin/resident" 2>/dev/null || true)
  if [[ "$code" == "000" || -z "$code" || "$code" == "404" ]]; then
    rm -f "$body"; return 0
  fi
  if [[ "$code" == "401" ]]; then
    rm -f "$body"; park_peers_fail "peer $base rejected TF_PARK_TOKEN (HTTP 401)"
  fi
  if [[ "$code" == "200" ]]; then
    mask=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(0 if d.get("parked") is True else d.get("resident_mask", 1))' "$body" 2>/dev/null || echo "1")
    if park_mask_clear "$mask"; then
      rm -f "$body"; return 0
    fi
  fi

  park_peers_log "parking active peer $base..."
  local payload="{\"nodes\":[${nodes_json}],\"holder\":\"${holder}\"}"
  for attempt in $(seq 1 100); do
    code=$(curl -sS -m 1800 -o "$body" -w '%{http_code}' -X POST "${auth[@]}" \
      -H 'Content-Type: application/json' -d "$payload" "$base/admin/park" 2>/dev/null || true)
    if [[ "$code" == "200" ]]; then
      mask=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(0 if d.get("parked") is True else d.get("resident_mask", 0))' "$body" 2>/dev/null || echo "0")
      park_mask_clear "$mask" || { rm -f "$body"; park_peers_fail "peer $base park left resident_mask=$mask"; }
      park_peers_log "parked $base"
      rm -f "$body"; return 0
    fi
    if [[ "$code" == "409" || "$code" == "503" ]]; then
      park_peers_log "peer $base busy (HTTP $code), retrying ($attempt/100)..."
      sleep 3
      continue
    fi
    if [[ "$code" == "000" || -z "$code" ]]; then
      rm -f "$body"; return 0
    fi
    local err_msg
    err_msg="$(cat "$body" 2>/dev/null || true)"
    rm -f "$body"
    park_peers_fail "peer $base returned HTTP $code: ${err_msg}"
  done
  rm -f "$body"
  park_peers_fail "peer $base stayed busy after 100 attempts"
}

park_peers() {
  [[ "${TF_PARK_BOOT:-0}" == "1" ]] && return 0
  local peers_csv="${TF_PARK_PEERS:-}"
  [[ -n "${peers_csv//[[:space:]]/}" ]] || return 0
  local token="${TF_PARK_TOKEN:-}"
  local holder="${TF_PARK_HOLDER:-nemochonk}"
  local nodes_csv="${TF_PARK_NODES:-spark-sgta,spark-s0}"
  local nodes_json="" part
  local parts=()
  IFS=',' read -ra parts <<< "$nodes_csv"
  for part in "${parts[@]}"; do
    part="${part//[[:space:]]/}"
    [[ -n "$part" ]] || continue
    [[ -z "$nodes_json" ]] || nodes_json+=","
    nodes_json+="\"${part}\""
  done
  local peer_parts=()
  IFS=',' read -ra peer_parts <<< "$peers_csv"
  for part in "${peer_parts[@]}"; do
    part="${part//[[:space:]]/}"
    [[ -n "$part" ]] || continue
    park_one_peer "$part" "$token" "$nodes_json" "$holder"
  done
}
