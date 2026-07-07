#!/usr/bin/env bash

set -Eeuo pipefail

# ===================== Config =====================
# Override with environment variables when needed.
llama_root_off="${LLAMA_ROOT_OFF:-/opt/llm/llama.cpp-b4977-m1}"
llama_root_on="${LLAMA_ROOT_ON:-/opt/llm/llama.cpp-b4977-m1-kv}"
server_bin_off="${LLAMA_SERVER_BIN_OFF:-${llama_root_off}/build/bin/llama-server}"
server_bin_on="${LLAMA_SERVER_BIN_ON:-${llama_root_on}/build/bin/llama-server}"

model_path="${MODEL_PATH:-/opt/models/Qwen2.5-0.5B-Instruct-int8.gguf}"
dataset_file="${1:-/opt/infer/kv-cache/datasets/kv-cache.json}"
results_root="${RESULTS_ROOT:-/opt/infer/kv-cache/results/batch-llama-kv-compare}"

server_port="${SERVER_PORT:-8080}"
threads="${THREADS:-8}"
ctx_size="${CTX_SIZE:-22000}"
server_ready_delay="${SERVER_READY_DELAY:-30}"

# Required test matrix.
concurrency_levels=(1 2)

# Required mode matrix.
modes=(kv_on)

# Dynamic-KV budgets when enabled.
kv_budget_on=(1024)

# runq.c(generate)-aligned KV config for llama.cpp runq-full.
# Mapping:
# - kv_dyn_max              <-> semantic_base_budget
# - kv_dyn_recent           <-> window_size
# - kv_dyn_sink             <-> fixed sink tokens (16)
# - kv_dyn_query(auto)      <-> dynamic instruction/query length detection
# - kv_dyn_decay            <-> decode_attention_decay_lambda
# - kv_dyn_branch_threshold <-> branch_threshold
# - kv_dyn_branch1_extra    <-> branch1_extra_capacity
# - kv_dyn_branch1_keep_ratio <-> branch1_retention_ratio
kv_dyn_recent="${KV_DYN_RECENT:-64}"
kv_dyn_sink="${KV_DYN_SINK:-16}"
kv_dyn_query="${KV_DYN_QUERY:-32}"
kv_dyn_decay="${KV_DYN_DECAY:-0.98}"
kv_dyn_decode_interval="${KV_DYN_DECODE_INTERVAL:-4}"
kv_dyn_decode_only="${KV_DYN_DECODE_ONLY:-1}"
kv_dyn_runq_full="${KV_DYN_RUNQ_FULL:-1}"
kv_dyn_branch_threshold="${KV_DYN_BRANCH_THRESHOLD:-256}"
kv_dyn_branch1_extra="${KV_DYN_BRANCH1_EXTRA:-100}"
kv_dyn_branch1_keep_ratio="${KV_DYN_BRANCH1_KEEP_RATIO:-0.80}"

# Keep runq.c(generate) behavior by default: auto-detect instruction/query length.
# Only force a fixed query length when KV_DYN_QUERY is explicitly provided by the caller.
kv_dyn_query_explicit=0
if [ "${KV_DYN_QUERY+x}" = x ]; then
  kv_dyn_query_explicit=1
fi

server_pid=""
sampler_pid=""

log_info() {
  printf "[%s] %s\n" "$(date '+%F %T')" "$*"
}

ensure_dep() {
  local cmd="$1"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "missing dependency: $cmd" >&2
    exit 1
  fi
}

max_array() {
  local max="$1"
  shift || true
  local v
  for v in "$@"; do
    if [ "$v" -gt "$max" ]; then
      max="$v"
    fi
  done
  printf '%s' "$max"
}

kill_port_if_busy() {
  local port="$1"
  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${port}/tcp" >/dev/null 2>&1 || true
  fi
  if command -v lsof >/dev/null 2>&1; then
    local pids
    pids=$(lsof -ti:"$port" || true)
    if [ -n "$pids" ]; then
      kill -9 $pids >/dev/null 2>&1 || true
    fi
  fi
}

wait_http_ready() {
  local base_url="http://127.0.0.1:${server_port}"
  for _ in $(seq 1 60); do
    if curl -s -m 1 -o /dev/null "$base_url/health"; then
      return 0
    fi
    if curl -s -m 1 -o /dev/null "$base_url/v1/models"; then
      return 0
    fi
    sleep 1
  done
  return 1
}

stop_sampler() {
  if [ -n "${sampler_pid:-}" ] && kill -0 "$sampler_pid" >/dev/null 2>&1; then
    kill "$sampler_pid" >/dev/null 2>&1 || true
    wait "$sampler_pid" >/dev/null 2>&1 || true
  fi
  sampler_pid=""
}

stop_server() {
  stop_sampler
  if [ -n "${server_pid:-}" ] && kill -0 "$server_pid" >/dev/null 2>&1; then
    kill "$server_pid" >/dev/null 2>&1 || true
    for _ in 1 2 3; do
      if ! kill -0 "$server_pid" >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
    kill -9 "$server_pid" >/dev/null 2>&1 || true
    wait "$server_pid" >/dev/null 2>&1 || true
  fi
  server_pid=""
  kill_port_if_busy "$server_port"
}

cleanup_all() {
  stop_server
}

trap cleanup_all EXIT INT TERM

start_server() {
  local mode="$1"      # kv_on | kv_off
  local kv_budget="$2" # numeric for kv_on, "off" for kv_off
  local conc="$3"
  local result_dir="$4"

  local llama_root=""
  local server_bin=""
  if [ "$mode" = "kv_on" ]; then
    llama_root="$llama_root_on"
    server_bin="$server_bin_on"
  else
    llama_root="$llama_root_off"
    server_bin="$server_bin_off"
  fi

  if [ ! -x "$server_bin" ]; then
    echo "llama-server not found or not executable: $server_bin" >&2
    exit 1
  fi

  kill_port_if_busy "$server_port"

  local parallel_slots="${SERVER_PARALLEL:-$conc}"
  local server_batch_size="${SERVER_BATCH_SIZE:-$conc}"

  local model_name="qwen-llama-kv-test-${mode}"
  if [ "$mode" = "kv_on" ]; then
    model_name="${model_name}-b${kv_budget}"
  fi

  local server_log="${result_dir}/server.log"
  : >"$server_log"

  local -a cmd=(
    "$server_bin"
    -m "$model_path"
    -a "$model_name"
    -c "$ctx_size"
    -t "$threads"
    --batch-size "$server_batch_size"
    -np "$parallel_slots"
    --port "$server_port"
    --host 0.0.0.0
  )

  if [ "$mode" = "kv_on" ]; then
    cmd+=(
      --kv-dyn
      --kv-dyn-max "$kv_budget"
      --kv-dyn-recent "$kv_dyn_recent"
      --kv-dyn-sink "$kv_dyn_sink"
      --kv-dyn-decay "$kv_dyn_decay"
      --kv-dyn-decode-interval "$kv_dyn_decode_interval"
      --kv-dyn-branch-threshold "$kv_dyn_branch_threshold"
      --kv-dyn-branch1-extra "$kv_dyn_branch1_extra"
      --kv-dyn-branch1-keep-ratio "$kv_dyn_branch1_keep_ratio"
    )

    if [ "$kv_dyn_query_explicit" = "1" ]; then
      cmd+=(--kv-dyn-query "$kv_dyn_query")
    fi

    if [ "$kv_dyn_decode_only" = "1" ]; then
      cmd+=(--kv-dyn-decode-only)
    fi
    if [ "$kv_dyn_runq_full" = "1" ]; then
      cmd+=(--kv-dyn-runq-full)
    fi
  fi

  log_info "start server mode=${mode}, kv_budget=${kv_budget}, root=${llama_root}, port=${server_port}, ctx_size=${ctx_size}, batch=${server_batch_size}, parallel=${parallel_slots}"
  "${cmd[@]}" >>"$server_log" 2>&1 &
  server_pid=$!

  if ! wait_http_ready; then
    echo "server failed to become ready, mode=${mode}" >&2
    stop_server
    exit 1
  fi

  if [ "${server_ready_delay}" -gt 0 ] 2>/dev/null; then
    log_info "server http ready, wait extra ${server_ready_delay}s for model warmup/stabilization"
    sleep "${server_ready_delay}"
  fi
}

detect_dataset_format() {
  local file="$1"
  local first
  first=$(tr -d '\r' <"$file" | sed -n '1{/^\s*$/d;p;q}') || true
  if [ "${first:0:1}" = "[" ]; then
    echo "array"
  else
    echo "jsonl"
  fi
}

dataset_length() {
  local file="$1"
  local fmt="$2"
  if [ "$fmt" = "array" ]; then
    jq -r 'length' "$file"
  else
    grep -cve '^\s*$' "$file" || true
  fi
}

request_body_by_index() {
  local file="$1"
  local fmt="$2"
  local idx="$3"
  local mode="$4"

  local item
  if [ "$fmt" = "array" ]; then
    item=$(jq -c ".[${idx}]" "$file")
  else
    item=$(sed -n "$((idx+1))p" "$file")
  fi

  if [ "$mode" = "kv_on" ]; then
    printf '%s' "$item" | jq -c '
    def user_prompt:
      if (.messages | type == "array") then
        ([.messages[] | select(.role == "user") | (.content // "")] | join("\n"))
      else
        (.prompt // .input // .text // "")
      end;
    {
      prompt: user_prompt,
      n_predict: ((.max_tokens // .n_predict // 128) | tonumber),
      stream: false,
      kv_dyn_user_prompt: user_prompt
    }'
  else
    printf '%s' "$item" | jq -c '
    {
      prompt: (.prompt // .input // .text // (
        if (.messages | type == "array") then
          ([.messages[] | select(.role == "user") | (.content // "")] | join("\n"))
        else
          ""
        end
      )),
      n_predict: ((.max_tokens // .n_predict // 128) | tonumber),
      stream: false
    }'
  fi
}

start_memory_sampler() {
  local pid="$1"
  local out_csv="$2"
  local interval="${3:-1}"

  {
    echo "timestamp,mem_percent,rss_kb"
    while kill -0 "$pid" >/dev/null 2>&1; do
      local ts
      ts=$(date '+%F %T')
      local stat
      stat=$(ps -p "$pid" -o %mem= -o rss= 2>/dev/null | awk '{print $1","$2}')
      if [ -n "$stat" ]; then
        echo "${ts},${stat}"
      fi
      sleep "$interval"
    done
  } >"$out_csv" &
  sampler_pid=$!
}

summarize_memory_csv() {
  local mem_csv="$1"
  local out_txt="$2"
  awk -F',' '
    NR == 1 { next }
    {
      mem = $2 + 0.0
      rss = $3 + 0.0
      n++
      mem_sum += mem
      rss_sum += rss
      if (n == 1 || mem < mem_min) mem_min = mem
      if (n == 1 || mem > mem_max) mem_max = mem
      if (n == 1 || rss < rss_min) rss_min = rss
      if (n == 1 || rss > rss_max) rss_max = rss
    }
    END {
      if (n == 0) {
        print "samples=0"
        exit
      }
      printf "samples=%d\n", n
      printf "mem_avg_percent=%.4f\n", mem_sum / n
      printf "mem_min_percent=%.4f\n", mem_min
      printf "mem_max_percent=%.4f\n", mem_max
      printf "rss_avg_mb=%.4f\n", (rss_sum / n) / 1024.0
      printf "rss_min_mb=%.4f\n", rss_min / 1024.0
      printf "rss_max_mb=%.4f\n", rss_max / 1024.0
    }
  ' "$mem_csv" >"$out_txt"
}

send_one_request_bg() {
  local seq="$1"
  local file="$2"
  local fmt="$3"
  local mode="$4"
  local req_dir="$5"
  local tmp_dir="$6"

  (
    set +e
    local req_json
    req_json=$(request_body_by_index "$file" "$fmt" "$seq" "$mode")

    local resp
    resp=$(curl --request POST \
            --url "http://127.0.0.1:${server_port}/completion" \
            --header "Content-Type: application/json" \
            --data "$req_json" \
            --silent \
            --show-error 2>&1)

    local curl_rc=$?
    {
      echo "==== REQUEST $seq ===="
      echo "REQ: $req_json"
      echo "RESP: $resp"
      echo
    } >>"${req_dir}/infer.txt"

    if [ $curl_rc -ne 0 ]; then
      echo "$seq" >"${tmp_dir}/error_${seq}.txt"
      : >"${tmp_dir}/done_${seq}.txt"
      exit 0
    fi

    local prompt_n=0
    local predicted_n=0
    if [ $curl_rc -eq 0 ]; then
      prompt_n=$(printf '%s' "$resp" | jq -r '(.prompt_n // .tokens_evaluated // 0) | tonumber' 2>/dev/null || echo 0)
      predicted_n=$(printf '%s' "$resp" | jq -r '(.predicted_n // .tokens_predicted // .n_predict // 0) | tonumber' 2>/dev/null || echo 0)
    fi

    echo "$prompt_n $predicted_n" >"${tmp_dir}/metrics_${seq}.txt"
    : >"${tmp_dir}/done_${seq}.txt"
  ) &
}

run_one_mode_one_concurrency() {
  local mode="$1"      # kv_on | kv_off
  local kv_budget="$2" # numeric for kv_on, "off" for kv_off
  local conc="$3"
  local fmt="$4"
  local total="$5"

  local mode_dir="${results_root}/${mode}"
  local run_dir="${mode_dir}/kv_budget_${kv_budget}/concurrency_${conc}"
  local tmp_dir="${run_dir}/tmp"
  mkdir -p "$tmp_dir"
  : >"${run_dir}/infer.txt"
  rm -f "${tmp_dir}"/metrics_*.txt "${tmp_dir}"/error_*.txt "${tmp_dir}"/done_*.txt >/dev/null 2>&1 || true

  local selected_root=""
  local selected_bin=""
  if [ "$mode" = "kv_on" ]; then
    selected_root="$llama_root_on"
    selected_bin="$server_bin_on"
  else
    selected_root="$llama_root_off"
    selected_bin="$server_bin_off"
  fi

  {
    echo "mode=${mode}"
    echo "concurrency=${conc}"
    echo "kv_budget=${kv_budget}"
    echo "kv_dyn_decode_interval=${kv_dyn_decode_interval}"
    echo "dataset=${dataset_file}"
    echo "total_requests=${total}"
    echo "model=${model_path}"
    echo "llama_root=${selected_root}"
    echo "server_bin=${selected_bin}"
    echo "time=$(date '+%F %T')"
    echo
  } >>"${run_dir}/infer.txt"

  start_server "$mode" "$kv_budget" "$conc" "$run_dir"
  start_memory_sampler "$server_pid" "${run_dir}/memory_usage.csv" 1

  local start_ns end_ns dur_ns dur_s
  start_ns=$(date +%s%N)

  local next_seq=0
  local completed=0
  local -a req_pids=()
  while [ "$completed" -lt "$total" ]; do
    while [ $((next_seq - completed)) -lt "$conc" ] && [ "$next_seq" -lt "$total" ]; do
      send_one_request_bg "$next_seq" "$dataset_file" "$fmt" "$mode" "$run_dir" "$tmp_dir"
      req_pids+=("$!")
      next_seq=$((next_seq + 1))
    done

    local progressed=0
    local done_file
    for done_file in "$tmp_dir"/done_*.txt; do
      [ -e "$done_file" ] || break
      rm -f "$done_file" || true
      completed=$((completed + 1))
      progressed=1
    done

    if [ "$progressed" -eq 0 ]; then
      sleep 0.05
    fi
  done

  local pid
  for pid in "${req_pids[@]}"; do
    wait "$pid" || true
  done

  end_ns=$(date +%s%N)
  dur_ns=$((end_ns - start_ns))
  dur_s=$(awk -v ns="$dur_ns" 'BEGIN{printf "%.6f", ns/1000000000}')

  stop_sampler

  local total_prompt=0
  local total_pred=0
  local metric_file
  for metric_file in "$tmp_dir"/metrics_*.txt; do
    [ -e "$metric_file" ] || break
    read -r p pr <"$metric_file" || true
    total_prompt=$((total_prompt + ${p:-0}))
    total_pred=$((total_pred + ${pr:-0}))
  done

  local error_count=0
  local err_file
  for err_file in "$tmp_dir"/error_*.txt; do
    [ -e "$err_file" ] || break
    error_count=$((error_count + 1))
  done

  local total_tokens=$((total_prompt + total_pred))
  local throughput
  throughput=$(awk -v t="$total_tokens" -v s="$dur_s" 'BEGIN{ if (s > 0) printf "%.6f", t/s; else print 0 }')

  summarize_memory_csv "${run_dir}/memory_usage.csv" "${run_dir}/memory_summary.txt"

  {
    echo "summary_prompt_tokens=${total_prompt}"
    echo "summary_completion_tokens=${total_pred}"
    echo "summary_total_tokens=${total_tokens}"
    echo "summary_duration_s=${dur_s}"
    echo "summary_throughput_tokens_per_s=${throughput}"
    echo "summary_error_count=${error_count}"
    echo
  } >>"${run_dir}/infer.txt"

  rm -rf "$tmp_dir"
  stop_server
}

main() {
  ensure_dep jq
  ensure_dep curl
  ensure_dep ps

  if [ ! -f "$dataset_file" ]; then
    echo "dataset file not found: $dataset_file" >&2
    exit 1
  fi

  mkdir -p "$results_root"

  local fmt total
  fmt=$(detect_dataset_format "$dataset_file")
  total=$(dataset_length "$dataset_file" "$fmt")
  if [ -z "$total" ] || [ "$total" -le 0 ]; then
    echo "dataset is empty: $dataset_file" >&2
    exit 1
  fi

  log_info "dataset=$dataset_file format=$fmt total=$total"
  log_info "result_root=$results_root"

  local mode kv_budget conc
  for mode in "${modes[@]}"; do
    if [ "$mode" = "kv_on" ]; then
      for kv_budget in "${kv_budget_on[@]}"; do
        for conc in "${concurrency_levels[@]}"; do
          log_info "run: mode=$mode kv_budget=$kv_budget concurrency=$conc"
          run_one_mode_one_concurrency "$mode" "$kv_budget" "$conc" "$fmt" "$total"
        done
      done
    else
      for conc in "${concurrency_levels[@]}"; do
        log_info "run: mode=$mode kv_budget=off concurrency=$conc"
        run_one_mode_one_concurrency "$mode" "off" "$conc" "$fmt" "$total"
      done
    fi
  done

  log_info "all tests finished"
}

main "$@"
