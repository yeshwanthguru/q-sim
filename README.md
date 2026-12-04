# q-sim

Simulation framework and experiments for the question: **when does a quantum planner pay off in a robot
control loop once hardware noise and call latency are counted?**

A PyBullet control loop calls a swappable quantum backend (ideal simulator, noise-scaled simulator, latency
injector) through one interface. The study uses QAOA for two-robot waypoint assignment and compares it with
classical baselines. Results so far are negative or conditional; see `paper/arxiv/main.tex` (compiled `main.pdf`).

## Layout

- `quantum_poc/` – backend interface, Aer backends, latency injector, QAOA, classical baselines, PyBullet loop
- `experiments/` – sweeps and analyses (noise/size, latency, shot budget, classical re-rank, noise-aware tuning, Holm corrections)
- `results/` – CSV outputs and logs from the runs
- `figures/` – paper figures generated from `results/`
- `tests/` – unit tests
- `paper/arxiv/` – the paper (LaTeX source and compiled PDF); `paper/arxiv_submission/` is the arXiv upload copy; `paper/draft.md` is a superseded earlier Markdown draft

## Setup

```
python -m venv .venv
. .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests
python run_poc.py
```

`qiskit-aer` ships a native library; on Windows machines with Application Control policies it can be blocked,
which is why development was done in WSL2 (Ubuntu, Python 3.14).

## Reproducing the experiments

```
python experiments/qaoa_sweep.py 30 6,8,10,12,14 results/qaoa_sweep30.csv 128
python experiments/summarize_sweep.py results/qaoa_sweep30.csv
python experiments/latency_study.py 40 10 results/latency_v3.csv
python experiments/classical_rerank.py 40 10,12 results/classical_rerank.csv
python experiments/shot_sweep.py 20 12 32,64,128,256,512 results/shot_sweep_n12.csv
python experiments/classical_rerank.py 40 14 results/classical_rerank14.csv
python experiments/noise_aware_tuning.py 20 12 1.0 60
python experiments/stream_study.py 20 8 10 results/stream.csv
python experiments/device_noise.py 20 10,12,14 results/device_noise.csv
python experiments/lookahead_study.py 12 16 10 results/lookahead.csv
python experiments/shot_sweep.py 20 10 32,64,128,256,512 results/shot_sweep_n10.csv
python experiments/shot_sweep.py 20 14 32,64,128,256,512 results/shot_sweep_n14.csv
python experiments/device_multi.py 20 10,12,14 results/device_multi.csv
python experiments/lookahead_study.py 12 16 10 results/lookahead_threshold.csv 0.5,1,2,3.5,5,10 1,2,3,4
python experiments/mitigation.py 20 10,12,14 8192 results/mitigation.csv
python experiments/holm_corrections.py
python experiments/make_figures.py
python experiments/render_frames.py --latency 1.0 --out figures/fig_frames.png
python experiments/make_fig_hw.py
```

`./run_all.sh` runs the tests and every command above (hours); `./run_all.sh --quick` is a tiny smoke run that
writes to `results/quick/`.

### Clean-room check

`bash scripts/reproduce_check.sh` (Linux/WSL) copies the repository into `~/repro_check/<timestamp>/`, builds a fresh
virtual environment from `requirements.txt`, then runs `pytest -q tests` and `bash run_all.sh --quick`, and prints
pass/fail per step (a few minutes). The full `run_all.sh` takes hours; `scale_study.py` benefits from a GPU Aer
build (`AER_DEVICE=GPU`).

`pytest -q tests` also works from the repository root (a `conftest.py` makes `quantum_poc` importable).

## Added in v0.12 (scheduling model, extras)

```
python experiments/analytic_model.py        # scheduling model vs the simulations (writes results/analytic_model_*.csv, fig12)
python experiments/replay_bootstrap.py      # bootstrap intervals for the latency replay
python experiments/exact_baseline.py 5 12,16,20,24,28,32,40 results/exact_baseline.csv 300   # exact MIP baseline
python experiments/three_robot_extras.py 20 6,7 results/three_robot_extras.csv 128 6          # depth and noise variants
```

## Citing

Archived on Zenodo: [10.5281/zenodo.24807474](https://doi.org/10.5281/zenodo.24807474) (concept DOI, always the latest version).

If you use this code or data, please cite it using `CITATION.cff` (GitHub's "Cite this repository" button reads it).

## Real hardware (small validation)

`quantum_poc/ibm_backend.py` and `experiments/hw_timing.py` submit the same QAOA circuits to an IBM Quantum
Open Plan backend with a hard QPU-time budget and later collect queue/execution times and sample quality:

```
python experiments/hw_timing.py submit 5 10,12,14 150     # 15 jobs, at most 150 QPU seconds
python experiments/hw_timing.py collect                   # writes results/hw_timing.csv
```

To drive the simulated robots with a plan sampled on the real device (frame-sequence figure), run the makespan
planner's circuit and render:

```
python experiments/hw_plan.py submit 788 20        # seed 788, at most 20 QPU seconds
python experiments/hw_plan.py collect              # writes results/hw_plan.json (counts and measured times)
python experiments/render_frames.py --hw results/hw_plan.json --out figures/fig_frames_hw.png
```

For the Bloch-sphere figure (single-qubit states of the hardware-study circuit: exact, ideal and noisy simulator,
and, once collected, the real device), run three tomography jobs and plot:

```
python experiments/bloch_sphere.py                              # simulator-only version
python experiments/hw_bloch.py submit 2048 30                   # X, Y, Z basis jobs, at most 30 QPU seconds
python experiments/hw_bloch.py collect                          # writes results/hw_bloch.json
python experiments/bloch_sphere.py --hw results/hw_bloch.json   # adds the hardware states
```

Credentials are read only from the environment (`QISKIT_IBM_TOKEN`, `QISKIT_IBM_INSTANCE`); nothing is stored
in the repository. The paper's hardware section (15 jobs on one device, one session) uses
`results/hw_timing.csv` and `results/hw_ledger.json`; every other result is simulation.

Seeds are fixed per instance. The latency values in the simulation studies are modelled; the hardware section reports one measured sample. The device
model uses an offline calibration snapshot (`qiskit-ibm-runtime` fake backends); no account or network is needed.

## License

Apache-2.0 (see `LICENSE`).

### Live closed loop and Bloch tomography on real hardware

```
python experiments/run_live.py --backend ibm --device ibm_marrakesh --instances 10 --budget 60   # live episodes, real calls
python experiments/make_fig_live.py results/live_ibm.csv                                         # table and fig10
python experiments/hw_bloch.py submit 2048 30 ibm_marrakesh && python experiments/hw_bloch.py collect
python experiments/bloch_sphere.py --hw results/hw_bloch.json                                    # fig9 with hardware states
python experiments/watch_sim.py --plan results/live_ibm_plans.json --seed 777 --mode sync --latency 9.4 --out figures/sim_episode_hw_sync.gif
```

`--backend fake` runs the same live loop offline on the noisy simulator with a slept delay.
