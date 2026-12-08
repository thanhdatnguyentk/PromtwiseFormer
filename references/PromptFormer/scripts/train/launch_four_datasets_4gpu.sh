#!/usr/bin/env bash
set -euo pipefail
set -o noclobber

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"

datasets=(wsj0_2mix libri2mix wham whamr)
scp_dirs=(
  scp_ss_8k_wsj0mix
  scp_ss_8k_libri
  scp_ss_8k_wham
  scp_ss_8k_whamr
)

if ! command -v "$python_bin" >/dev/null 2>&1; then
  echo "Python environment is unavailable: $python_bin" >&2
  exit 1
fi
python_bin="$(command -v "$python_bin")"

log_dir="$repo_dir/logs/four_datasets"
pid_dir="$repo_dir/run_pids/four_datasets"
mkdir -p "$log_dir" "$pid_dir"

for gpu in 0 1 2 3; do
  dataset="${datasets[$gpu]}"
  config="$repo_dir/configs/datasets/$dataset.yaml"
  scp_dir="$repo_dir/data/${scp_dirs[$gpu]}"
  output_dir="$repo_dir/outputs/promptformer_$dataset"
  log_path="$log_dir/promptformer_$dataset.log"
  pid_path="$pid_dir/promptformer_$dataset.pid"

  [[ -f "$config" ]] || { echo "Missing config: $config" >&2; exit 1; }
  [[ -d "$scp_dir" ]] || { echo "Missing SCP directory: $scp_dir" >&2; exit 1; }
  for manifest in \
    tr_mix.scp tr_s1.scp tr_s2.scp \
    cv_mix.scp cv_s1.scp cv_s2.scp \
    tt_mix.scp tt_s1.scp tt_s2.scp
  do
    [[ -s "$scp_dir/$manifest" ]] || {
      echo "Missing or empty manifest: $scp_dir/$manifest" >&2
      exit 1
    }
  done
  [[ ! -e "$output_dir" ]] || { echo "Output already exists: $output_dir" >&2; exit 1; }
  [[ ! -e "$log_path" ]] || { echo "Log already exists: $log_path" >&2; exit 1; }
  [[ ! -e "$pid_path" ]] || { echo "PID file already exists: $pid_path" >&2; exit 1; }
done

for gpu in 0 1 2 3; do
  dataset="${datasets[$gpu]}"
  config="$repo_dir/configs/datasets/$dataset.yaml"
  log_path="$log_dir/promptformer_$dataset.log"
  pid_path="$pid_dir/promptformer_$dataset.pid"

  (
    cd "$repo_dir"
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONDONTWRITEBYTECODE=1 \
      nohup "$python_bin" -m promptformer train --config "$config" >"$log_path" 2>&1 &
    run_pid=$!
    printf '%s\n' "$run_pid" >"$pid_path"
    echo "Started PromptFormer/$dataset on physical GPU $gpu (PID $run_pid)"
  )
done
