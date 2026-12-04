#!/usr/bin/env bash
# Regenerate every result and figure from scratch (several hours on one machine). Run from the repo root
# inside the virtual environment. Pass --quick for a tiny smoke run that writes to results/quick/.
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest -q tests

if [ "${1:-}" = "--quick" ]; then
  R=results/quick; mkdir -p "$R"
  python experiments/qaoa_sweep.py 2 6,8 "$R/qaoa_sweep.csv" 64
  python experiments/shot_sweep.py 2 8 32,64 "$R/shot_sweep.csv"
  python experiments/mitigation.py 2 8 2048 "$R/mitigation.csv"
  python experiments/device_multi.py 1 8 "$R/device_multi.csv"
  python experiments/lookahead_study.py 2 4 8 "$R/lookahead.csv" 5,10 1,2
  python experiments/classical_strong.py 2 8 "$R/classical_strong.csv"
  python experiments/scale_study.py 1 8 "$R/scale_study.csv" 32
  python experiments/sensitivity.py 1 "$R/sensitivity.csv" 1
  python experiments/latency_replay.py 1 4 4 2 "$R/latency_replay.csv"
  python experiments/parallel_queue_test.py 1 "$R/parallel_queue_test.csv" 1
  python experiments/three_robot_study.py 1 4 "$R/three_robot_study.csv" 32 1
  # classical_tuned.py is not run in --quick: its output paths are hard-coded to results/ (it would overwrite them)
  exit 0
fi

python experiments/qaoa_sweep.py 30 6,8,10,12,14 results/qaoa_sweep30.csv 128
python experiments/summarize_sweep.py results/qaoa_sweep30.csv
python experiments/latency_study.py 40 10 results/latency_v3.csv
python experiments/classical_rerank.py 40 10,12 results/classical_rerank.csv
python experiments/classical_rerank.py 40 14 results/classical_rerank14.csv
python experiments/shot_sweep.py 20 12 32,64,128,256,512 results/shot_sweep_n12.csv
python experiments/shot_sweep.py 20 10 32,64,128,256,512 results/shot_sweep_n10.csv
python experiments/shot_sweep.py 20 14 32,64,128,256,512 results/shot_sweep_n14.csv
python experiments/noise_aware_tuning.py 20 12 1.0 60
python experiments/stream_study.py 20 8 10 results/stream.csv
python experiments/device_noise.py 20 10,12,14 results/device_noise.csv
python experiments/device_multi.py 20 10,12,14 results/device_multi.csv
python experiments/lookahead_study.py 12 16 10 results/lookahead.csv
python experiments/lookahead_study.py 12 16 10 results/lookahead_threshold.csv 0.5,1,2,3.5,5,10 1,2,3,4
python experiments/mitigation.py 20 10,12,14 8192 results/mitigation.csv
python experiments/holm_corrections.py
python experiments/latency_replay.py 12 8 10 5 results/latency_replay.csv
python experiments/sensitivity.py 12 results/sensitivity.csv 8
python experiments/classical_strong.py 40 10,12,14 results/classical_strong.csv
# scale_study benefits from a GPU Aer build: AER_DEVICE=GPU python experiments/scale_study.py ...
python experiments/analytic_model.py
python experiments/replay_bootstrap.py
python experiments/exact_baseline.py 5 12,16,20,24,28,32,40 results/exact_baseline.csv 300
python experiments/three_robot_extras.py 20 6,7 results/three_robot_extras.csv 128 6
python experiments/scale_study.py 10 16 results/scale_study.csv 128
python experiments/scale_study.py 20 18 results/scale_study_n18_20inst.csv 128
AER_DEVICE=GPU TUNE_DEVICE=GPU python experiments/scale_study.py 30 20 results/scale_study_n20_gpu30.csv 128   # n=20 needs the CuPy angle tuning (experiments/gpu_tune.py)
python experiments/parallel_queue_test.py 12 results/parallel_queue_test.csv 4
python experiments/classical_tuned.py 40 10,12,14   # needs results/classical_strong.csv from the line above
python experiments/three_robot_study.py 20 5,6,7 results/three_robot_study.csv 128 3
# (experiments/make_fig_live.py needs IBM access and is intentionally not run here)
python experiments/make_figures.py
python experiments/render_frames.py --latency 1.0 --out figures/fig_frames.png
python experiments/make_fig_hw.py
