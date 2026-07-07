#!/usr/bin/env bash

set -Eeuo pipefail

# ===================== Config =====================
# Optional: set FASTLLM_VENV_DIR=/root/envs/your-env before running.
venv_dir="${FASTLLM_VENV_DIR:-/root/envs/fastllm-kv-cache}"

model_path="${MODEL_PATH:-/opt/models/Qwen2.5-0.5B-Instruct-int8.flm}"
dataset_file="${1:-/opt/infer/kv-cache/datasets/kv-cache.json}"
results_root="${RESULTS_ROOT:-/opt/infer/kv-cache/results/batch-fastllm-kv-compare}"

server_port="${SERVER_PORT:-8080}"
threads="${THREADS:-4}"
server_max_batch="${SERVER_MAX_BATCH:-16}"

# Required test matrix.
concurrency_levels=(2 16)

# Required mode matrix.
modes=(kv_off)

# Dynamic-KV budgets when enabled.
kv_budget_on=(128)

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

activate_env() {
  if [ -n "$venv_dir" ]; then
    if [ ! -f "$venv_dir/bin/activate" ]; then
      echo "venv activate script not found: $venv_dir/bin/activate" >&2
      exit 1
    fi
    # shellcheck disable=SC1090
    . "$venv_dir/bin/activate"
  fi
}

deactivate_env_safe() {
  if command -v deactivate >/dev/null 2>&1; then
    deactivate || true
  fi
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
    if curl -s -m 1 -o /dev/null "$base_url/v1/models"; then
      return 0
    fi
    sleep 1
  done
  return 1
}

start_server() {
  local mode="$1"      # kv_on | kv_off
  local kv_budget="$2" # numeric for kv_on, "off" for kv_off
  local result_dir="$3"

  kill_port_if_busy "$server_port"
  activate_env

  local model_name="qwen-kv-test-${mode}"
  if [ "$mode" = "kv_on" ]; then
    model_name="${model_name}-b${kv_budget}"
  fi
  local server_log="${result_dir}/server.log"
  : >"$server_log"

  log_info "start server mode=${mode}, kv_budget=${kv_budget}, port=${server_port}"

  if [ "$mode" = "kv_on" ]; then
    FASTLLM_DYNAMIC_KV_DEBUG=1 python -m ftllm.server \
      --dtype int8 \
      --atype float16 \
      --max_batch "$server_max_batch" \
      -t "$threads" \
      -p "$model_path" \
      --port "$server_port" \
      --model_name "$model_name" \
      --kv_dynamic \
      --kv_budget "$kv_budget" \
      >>"$server_log" 2>&1 &
  else
    FASTLLM_DYNAMIC_KV_DEBUG=1 python -m ftllm.server \
      --dtype int8 \
      --atype float16 \
      --max_batch "$server_max_batch" \
      -t "$threads" \
      -p "$model_path" \
      --port "$server_port" \
      --model_name "$model_name" \
      >>"$server_log" 2>&1 &
  fi
  server_pid=$!

  if ! wait_http_ready; then
    echo "server failed to become ready, mode=${mode}" >&2
    stop_server
    exit 1
  fi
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
  deactivate_env_safe
}

cleanup_all() {
  stop_server
}

trap cleanup_all EXIT INT TERM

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
  local model_name="$4"

  local item
  if [ "$fmt" = "array" ]; then
    item=$(jq -c ".[${idx}]" "$file")
  else
    item=$(sed -n "$((idx+1))p" "$file")
  fi

  printf '%s' "$item" | jq -c --arg model "$model_name" '{
    model: $model,
    stream: false,
    max_tokens: ((.max_tokens // .n_predict // 128) | tonumber),
    messages: (
      if (.messages | type == "array") then
        .messages
      else
        [{"role":"user","content":(.prompt // .input // .text // "")}]
      end
    )
  }'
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
  local model_name="$4"
  local req_dir="$5"
  local tmp_dir="$6"

  (
    set +e
    local req_json
    req_json=$(request_body_by_index "$file" "$fmt" "$seq" "$model_name")

    local resp
    resp=$(curl "http://127.0.0.1:${server_port}/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d "$req_json" \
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

    if ! printf '%s' "$resp" | jq -e '.usage and (.usage.prompt_tokens|type=="number") and (.usage.completion_tokens|type=="number")' >/dev/null 2>&1; then
      echo "$seq" >"${tmp_dir}/error_${seq}.txt"
      : >"${tmp_dir}/done_${seq}.txt"
      exit 0
    fi

    local prompt_n completion_n
    prompt_n=$(printf '%s' "$resp" | jq -r '.usage.prompt_tokens')
    completion_n=$(printf '%s' "$resp" | jq -r '.usage.completion_tokens')
    echo "$prompt_n $completion_n" >"${tmp_dir}/metrics_${seq}.txt"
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

  local model_name="qwen-kv-test-${mode}"
  if [ "$mode" = "kv_on" ]; then
    model_name="${model_name}-b${kv_budget}"
  fi

  {
    echo "mode=${mode}"
    echo "concurrency=${conc}"
    echo "kv_budget=${kv_budget}"
    echo "dataset=${dataset_file}"
    echo "total_requests=${total}"
    echo "time=$(date '+%F %T')"
    echo
  } >>"${run_dir}/infer.txt"

  start_server "$mode" "$kv_budget" "$run_dir"
  start_memory_sampler "$server_pid" "${run_dir}/memory_usage.csv" 1

  local start_ns end_ns dur_ns dur_s
  start_ns=$(date +%s%N)

  local next_seq=0
  local completed=0
  local -a req_pids=()
  while [ "$completed" -lt "$total" ]; do
    while [ $((next_seq - completed)) -lt "$conc" ] && [ "$next_seq" -lt "$total" ]; do
      send_one_request_bg "$next_seq" "$dataset_file" "$fmt" "$model_name" "$run_dir" "$tmp_dir"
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
  local total_completion=0
  local metric_file
  for metric_file in "$tmp_dir"/metrics_*.txt; do
    [ -e "$metric_file" ] || break
    read -r p c <"$metric_file" || true
    total_prompt=$((total_prompt + ${p:-0}))
    total_completion=$((total_completion + ${c:-0}))
  done

  local error_count=0
  local err_file
  for err_file in "$tmp_dir"/error_*.txt; do
    [ -e "$err_file" ] || break
    error_count=$((error_count + 1))
  done

  local total_tokens=$((total_prompt + total_completion))
  local throughput
  throughput=$(awk -v t="$total_tokens" -v s="$dur_s" 'BEGIN{ if (s>0) printf "%.6f", t/s; else print 0 }')

  summarize_memory_csv "${run_dir}/memory_usage.csv" "${run_dir}/memory_summary.txt"

  {
    echo "summary_prompt_tokens=${total_prompt}"
    echo "summary_completion_tokens=${total_completion}"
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
