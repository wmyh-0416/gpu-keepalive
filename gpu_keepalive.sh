#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH="${SCRIPT_DIR}/gpu_keepalive.sh"
STATE_DIR="${GPU_KEEPALIVE_STATE_DIR:-${SCRIPT_DIR}/.gpu_keepalive}"
SOURCE_FILE="${SCRIPT_DIR}/gpu_keepalive.cu"
WORKER_BIN="${STATE_DIR}/gpu_keepalive_worker"
LOG_FILE="${STATE_DIR}/keepalive.log"
MONITOR_PID_FILE="${STATE_DIR}/monitor.pid"
WORKER_PID_FILE="${STATE_DIR}/worker.pid"
CURRENT_WORKER_PID=""

MODE="${1:-start}"
if [[ $# -gt 0 ]]; then
  shift
fi

GPU_INDEX=0
MATRIX_SIZE=2048
POLL_INTERVAL=0.2

usage() {
  cat <<'EOF'
Usage:
  ./gpu_keepalive.sh start [--gpu 0] [--n 2048] [--poll 0.2]
  ./gpu_keepalive.sh stop
  ./gpu_keepalive.sh status
  ./gpu_keepalive.sh build
  ./gpu_keepalive.sh logs
  ./gpu_keepalive.sh clean

Modes:
  start   Compile the CUDA worker if needed and launch a detached monitor.
  stop    Stop the monitor and worker managed by this checkout.
  status  Show monitor/worker state for this checkout.
  build   Compile the CUDA worker without starting the monitor.
  logs    Tail the keepalive log file.
  clean   Remove generated binaries, pid files, and logs after stopping.

Notes:
  - The monitor keeps a low-priority CUDA SGEMM worker alive while the target GPU is idle.
  - If another compute process appears on the same GPU, the worker pauses automatically.
  - Once the GPU becomes idle again, the worker resumes automatically.
  - This utility is Linux/CUDA specific and depends on nvcc + nvidia-smi.
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --gpu)
        GPU_INDEX="$2"
        shift 2
        ;;
      --n)
        MATRIX_SIZE="$2"
        shift 2
        ;;
      --poll)
        POLL_INTERVAL="$2"
        shift 2
        ;;
      *)
        echo "Unknown argument: $1" >&2
        usage >&2
        exit 1
        ;;
    esac
  done
}

log_line() {
  ensure_state_dir
  echo "$(date -Is) $*" >>"$LOG_FILE"
}

ensure_state_dir() {
  mkdir -p "$STATE_DIR"
}

require_command() {
  local command_name="$1"
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "Missing required command: $command_name" >&2
    exit 1
  fi
}

worker_running() {
  [[ -f "$WORKER_PID_FILE" ]] || return 1
  local pid
  pid=$(<"$WORKER_PID_FILE")
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null
}

monitor_running() {
  [[ -f "$MONITOR_PID_FILE" ]] || return 1
  local pid
  pid=$(<"$MONITOR_PID_FILE")
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null
}

cleanup_pid_files() {
  rm -f "$MONITOR_PID_FILE" "$WORKER_PID_FILE"
}

validate_gpu_access() {
  require_command nvidia-smi
  if ! nvidia-smi -i "$GPU_INDEX" --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
    echo "Unable to access GPU index ${GPU_INDEX} via nvidia-smi." >&2
    exit 1
  fi
}

build_worker() {
  ensure_state_dir
  require_command nvcc

  if [[ -x "$WORKER_BIN" && "$SOURCE_FILE" -ot "$WORKER_BIN" ]]; then
    return
  fi

  log_line "compiling CUDA worker"
  nvcc -O3 --use_fast_math -std=c++17 -o "$WORKER_BIN" "$SOURCE_FILE"
}

gpu_compute_pids() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi

  nvidia-smi -i "$GPU_INDEX" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | awk 'NF {gsub(/ /, "", $1); print $1}' \
    | sort -u
}

find_competitor_pid() {
  local self_pid="$1"
  local pid
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    if [[ "$pid" != "$self_pid" ]]; then
      echo "$pid"
      return 0
    fi
  done < <(gpu_compute_pids)

  return 1
}

wait_for_process_exit() {
  local pid="$1"
  local deadline=100

  while (( deadline > 0 )) && kill -0 "$pid" 2>/dev/null; do
    sleep 0.1
    ((deadline--))
  done

  if kill -0 "$pid" 2>/dev/null; then
    kill -KILL "$pid" 2>/dev/null || true
  fi

  wait "$pid" 2>/dev/null || true
}

start_worker() {
  CUDA_VISIBLE_DEVICES="$GPU_INDEX" nice -n 19 "$WORKER_BIN" --n "$MATRIX_SIZE" >>"$LOG_FILE" 2>&1 &
  CURRENT_WORKER_PID=$!
  echo "$CURRENT_WORKER_PID" >"$WORKER_PID_FILE"
  log_line "worker started pid=${CURRENT_WORKER_PID} gpu=${GPU_INDEX} n=${MATRIX_SIZE}"
}

stop_worker() {
  local pid="${1:-}"

  if [[ -z "$pid" ]]; then
    if [[ -f "$WORKER_PID_FILE" ]]; then
      pid=$(<"$WORKER_PID_FILE")
    else
      pid="${CURRENT_WORKER_PID:-}"
    fi
  fi

  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    wait_for_process_exit "$pid"
  fi

  CURRENT_WORKER_PID=""
  rm -f "$WORKER_PID_FILE"
}

cleanup_stale_local_processes() {
  pkill -TERM -f "${SCRIPT_PATH} run" 2>/dev/null || true
  pkill -TERM -f "${WORKER_BIN}" 2>/dev/null || true
  sleep 1
  pkill -KILL -f "${SCRIPT_PATH} run" 2>/dev/null || true
  pkill -KILL -f "${WORKER_BIN}" 2>/dev/null || true
}

run_monitor() {
  ensure_state_dir
  parse_args "$@"
  validate_gpu_access
  build_worker

  if monitor_running; then
    echo "Monitor already running with PID $(<"$MONITOR_PID_FILE")"
    exit 0
  fi

  echo "$$" >"$MONITOR_PID_FILE"
  rm -f "$WORKER_PID_FILE"
  log_line "monitor started gpu=${GPU_INDEX} n=${MATRIX_SIZE} poll=${POLL_INTERVAL}"
  log_line "monitor pid=$$"

  cleanup() {
    stop_worker
    cleanup_pid_files
  }

  trap cleanup EXIT INT TERM

  local competitor_pid=""
  local worker_pid=""
  local state="init"
  while true; do
    if worker_running; then
      worker_pid=$(<"$WORKER_PID_FILE")
      CURRENT_WORKER_PID="$worker_pid"
    else
      worker_pid=""
      CURRENT_WORKER_PID=""
      rm -f "$WORKER_PID_FILE"
    fi

    competitor_pid=$(find_competitor_pid "${worker_pid:-0}" || true)
    if [[ -n "$competitor_pid" ]]; then
      if [[ -n "$worker_pid" ]]; then
        log_line "detected competing compute pid=${competitor_pid}; pausing worker pid=${worker_pid}"
        stop_worker "$worker_pid"
      elif [[ "$state" != "paused" ]]; then
        log_line "gpu ${GPU_INDEX} busy with pid=${competitor_pid}; waiting"
      fi
      state="paused"
    else
      if [[ -z "$worker_pid" ]]; then
        start_worker
      elif [[ "$state" != "active" ]]; then
        log_line "worker pid=${worker_pid} already active"
      fi
      state="active"
    fi

    sleep "$POLL_INTERVAL"
  done
}

start_monitor() {
  ensure_state_dir
  parse_args "$@"
  validate_gpu_access
  build_worker

  if monitor_running; then
    echo "Monitor already running with PID $(<"$MONITOR_PID_FILE")"
    exit 0
  fi

  setsid "$SCRIPT_PATH" run --gpu "$GPU_INDEX" --n "$MATRIX_SIZE" --poll "$POLL_INTERVAL" \
    >>"$LOG_FILE" 2>&1 < /dev/null &
  local monitor_pid=$!
  sleep 0.2

  if kill -0 "$monitor_pid" 2>/dev/null; then
    echo "Started monitor PID ${monitor_pid}. Log: ${LOG_FILE}"
  else
    echo "Monitor failed to start. Check ${LOG_FILE}" >&2
    exit 1
  fi
}

stop_monitor() {
  local pid=""
  if monitor_running; then
    pid=$(<"$MONITOR_PID_FILE")
    kill -TERM "$pid" 2>/dev/null || true
  fi

  if worker_running; then
    pid=$(<"$WORKER_PID_FILE")
    kill -TERM "$pid" 2>/dev/null || true
    wait_for_process_exit "$pid"
  fi

  cleanup_stale_local_processes
  cleanup_pid_files
  echo "Stopped."
}

status_monitor() {
  local competitor_pid=""
  competitor_pid=$(find_competitor_pid 0 || true)

  if monitor_running; then
    echo "monitor: running (pid $(<"$MONITOR_PID_FILE"))"
  else
    echo "monitor: stopped"
  fi

  if worker_running; then
    echo "worker: running (pid $(<"$WORKER_PID_FILE"))"
  elif monitor_running && [[ -n "$competitor_pid" ]]; then
    echo "worker: paused (gpu busy with pid ${competitor_pid})"
  elif monitor_running; then
    echo "worker: idle, waiting to (re)start"
  else
    echo "worker: stopped"
  fi

  echo "state_dir: $STATE_DIR"
  echo "log: $LOG_FILE"
}

build_only() {
  build_worker
  echo "Built worker: $WORKER_BIN"
}

show_logs() {
  ensure_state_dir
  touch "$LOG_FILE"
  tail -n "${GPU_KEEPALIVE_LOG_TAIL:-50}" -f "$LOG_FILE"
}

clean_state() {
  if monitor_running || worker_running; then
    stop_monitor
  fi
  rm -rf "$STATE_DIR"
  echo "Removed state directory: $STATE_DIR"
}

case "$MODE" in
  start)
    start_monitor "$@"
    ;;
  run)
    run_monitor "$@"
    ;;
  stop)
    stop_monitor
    ;;
  status)
    status_monitor
    ;;
  build)
    build_only
    ;;
  logs)
    show_logs
    ;;
  clean)
    clean_state
    ;;
  *)
    usage >&2
    exit 1
    ;;
esac
